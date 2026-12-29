//! The basic operators of the ONNX interpreter (fork T1a): arithmetic with ONNX broadcasting, comparisons, shape and data movement,
//! reductions, MatMul/Gemm, Softmax, Cast, RandomNormalLike and the other small ones of the Kitten TTS 2 graphs.
//! The convolutions, the LSTM, Resize, LayerNormalization, DequantizeLinear and Pad live in `ops_nn.rs` (another hand) and are
//! wired in `wire.rs`.
//!
//! Semantics follow ONNX opsets 17 and 21 (an operator that took an attribute before and takes an input now accepts both).
//! Every size is checked, nothing here panics on a bad input: a failure is an English `Err`.

use std::borrow::Cow;

use rayon::prelude::*;

use super::a40_onnx_plant;
use super::a41_canora_plant;
use super::exec::Ctx;
use super::graph::Node;
use super::ops_nn::{f16_bits_to_f32, f32_to_f16_bits};
use super::proto::AttrVal;
use super::tensor::{c_strides, check_bytes, checked_numel, elem_bytes, R};
use super::types::{Tensor, TensorData};

/// A required input.
pub(crate) fn need<'a>(ins: &[Option<&'a Tensor>], k: usize, op: &str) -> R<&'a Tensor> {
    ins.get(k).copied().flatten().ok_or_else(|| format!("onnx: {op} needs input {k}"))
}

/// An optional input (`None` when it is missing or its name is empty).
pub(crate) fn opt<'a>(ins: &[Option<&'a Tensor>], k: usize) -> Option<&'a Tensor> {
    ins.get(k).copied().flatten()
}

// ------------------------------------------------------------------------------------------------ broadcasting

/// The multidirectional broadcast of two shapes.
fn bcast_shape(a: &[usize], b: &[usize]) -> R<Vec<usize>> {
    let r = a.len().max(b.len());
    let mut out = vec![0usize; r];
    for i in 0..r {
        let da = if i + a.len() >= r { a[i + a.len() - r] } else { 1 };
        let db = if i + b.len() >= r { b[i + b.len() - r] } else { 1 };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(format!("onnx: the shapes {a:?} and {b:?} do not broadcast"));
        };
    }
    Ok(out)
}

/// The stride (in elements) that walks `shape` while an output of `out_rank` dimensions is walked: 0 for a broadcast dimension.
fn bstrides(shape: &[usize], out_rank: usize) -> Vec<usize> {
    let mut st = vec![0usize; out_rank];
    let mut acc: usize = 1;
    for i in (0..shape.len()).rev() {
        let o = out_rank - shape.len() + i;
        st[o] = if shape[i] == 1 && !a40_onnx_plant(1) { 0 } else { acc };
        acc = acc.saturating_mul(shape[i]);
    }
    st
}

/// Walks every position of the output shape `out` in row-major order and calls `f(flat index, [offset of each input])`.
fn bcast_walk<const N: usize>(out: &[usize], st: [&[usize]; N], mut f: impl FnMut(usize, [usize; N])) {
    if out.iter().any(|&d| d == 0) {
        return;
    }
    let r = out.len();
    if r == 0 {
        f(0, [0usize; N]);
        return;
    }
    let last = out[r - 1];
    let mut idx = vec![0usize; r];
    let mut base = [0usize; N];
    let mut flat = 0usize;
    loop {
        let mut off = base;
        for _ in 0..last {
            f(flat, off);
            flat += 1;
            for k in 0..N {
                off[k] += st[k][r - 1];
            }
        }
        // advance the outer dimensions (all but the last)
        let mut d = r - 1;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            for k in 0..N {
                base[k] += st[k][d];
            }
            if idx[d] < out[d] {
                break;
            }
            for k in 0..N {
                base[k] -= st[k][d] * out[d];
            }
            idx[d] = 0;
        }
    }
}

/// A binary function over two broadcast inputs.
pub(crate) fn bcast2<A: Copy, B: Copy, O>(x: &[A], xs: &[usize], y: &[B], ys: &[usize], f: impl Fn(A, B) -> O) -> R<(Vec<O>, Vec<usize>)> {
    if xs == ys {
        let out: Vec<O> = x.iter().zip(y.iter()).map(|(&p, &q)| f(p, q)).collect();
        return Ok((out, xs.to_vec()));
    }
    let os = bcast_shape(xs, ys)?;
    let n = checked_numel(&os)?;
    check_bytes(n, std::mem::size_of::<O>().max(1))?;
    if y.len() == 1 && os == xs {
        let q = y[0];
        return Ok((x.iter().map(|&p| f(p, q)).collect(), os));
    }
    if x.len() == 1 && os == ys {
        let p = x[0];
        return Ok((y.iter().map(|&q| f(p, q)).collect(), os));
    }
    let sx = bstrides(xs, os.len());
    let sy = bstrides(ys, os.len());
    let mut out: Vec<O> = Vec::with_capacity(n);
    bcast_walk(&os, [sx.as_slice(), sy.as_slice()], |_, o| out.push(f(x[o[0]], y[o[1]])));
    Ok((out, os))
}

// ------------------------------------------------------------------------------------------------ data movement helpers

/// Applies a generic data-movement function to the data of a tensor, keeping its element type.
macro_rules! mv {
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

/// Copies `out_shape` elements walking `src` with the given strides (may be negative or zero) from `offset`.
fn strided_copy<T: Clone>(src: &[T], out_shape: &[usize], strides: &[isize], offset: isize) -> Vec<T> {
    let n: usize = out_shape.iter().product();
    let mut out: Vec<T> = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let r = out_shape.len();
    if r == 0 {
        out.push(src[offset as usize].clone());
        return out;
    }
    let last = out_shape[r - 1];
    let ls = strides[r - 1];
    let mut idx = vec![0usize; r - 1];
    let mut base = offset;
    loop {
        let mut o = base;
        for _ in 0..last {
            out.push(src[o as usize].clone());
            o += ls;
        }
        let mut d = r - 1;
        loop {
            if d == 0 {
                return out;
            }
            d -= 1;
            idx[d] += 1;
            base += strides[d];
            if idx[d] < out_shape[d] {
                break;
            }
            base -= strides[d] * out_shape[d] as isize;
            idx[d] = 0;
        }
    }
}

fn with_shape(x: &Tensor, shape: Vec<usize>) -> Tensor {
    Tensor { shape, data: x.data.clone() }
}

fn to_usize_dims(v: &[i64], what: &str) -> R<Vec<usize>> {
    let mut out = Vec::with_capacity(v.len());
    for &d in v {
        if d < 0 {
            return Err(format!("onnx: {what} has a negative dimension"));
        }
        out.push(usize::try_from(d).map_err(|_| format!("onnx: {what} has a dimension that is too large"))?);
    }
    Ok(out)
}

fn norm_axis(axis: i64, rank: usize, what: &str) -> R<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(format!("onnx: {what}: axis {axis} is outside the rank {rank}"));
    }
    Ok(a as usize)
}

// ------------------------------------------------------------------------------------------------ unary

pub(crate) fn unary_f32(t: &Tensor, op: &str, f: impl Fn(f32) -> f32) -> R<Tensor> {
    let v = t.f32s().map_err(|_| format!("onnx: {op} needs a float32 input, got {}", t.type_name()))?;
    Ok(Tensor::of_f32(t.shape.clone(), v.iter().map(|&x| f(x)).collect()))
}

pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// ONNX `Round`: halves go to the even neighbour.
pub(crate) fn round_half_even(x: f32) -> f32 {
    if a40_onnx_plant(14) {
        x.round()
    } else {
        x.round_ties_even()
    }
}

// ------------------------------------------------------------------------------------------------ arithmetic

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Arith {
    Add,
    Sub,
    Mul,
    Div,
}

fn floor_div_i64(p: i64, q: i64) -> i64 {
    let d = p.wrapping_div(q);
    if p.wrapping_rem(q) != 0 && ((p < 0) != (q < 0)) {
        d - 1
    } else {
        d
    }
}

fn floor_div_i32(p: i32, q: i32) -> i32 {
    let d = p.wrapping_div(q);
    if p.wrapping_rem(q) != 0 && ((p < 0) != (q < 0)) {
        d - 1
    } else {
        d
    }
}

/// Add, Sub, Mul and Div of float32, int64 or int32 (integer Div truncates toward zero).
pub(crate) fn arith(op: Arith, a: &Tensor, b: &Tensor) -> R<Tensor> {
    match (&a.data, &b.data) {
        (TensorData::F32(x), TensorData::F32(y)) => {
            let (o, s) = match op {
                Arith::Add => bcast2(x, &a.shape, y, &b.shape, |p, q| p + q)?,
                Arith::Sub => bcast2(x, &a.shape, y, &b.shape, |p, q| p - q)?,
                Arith::Mul => bcast2(x, &a.shape, y, &b.shape, |p, q| p * q)?,
                Arith::Div => bcast2(x, &a.shape, y, &b.shape, |p, q| p / q)?,
            };
            Ok(Tensor::of_f32(s, o))
        }
        (TensorData::I64(x), TensorData::I64(y)) => {
            if op == Arith::Div && y.iter().any(|&q| q == 0) {
                return Err("onnx: integer division by zero".to_string());
            }
            let (o, s) = match op {
                Arith::Add => bcast2(x, &a.shape, y, &b.shape, |p: i64, q: i64| p.wrapping_add(q))?,
                Arith::Sub => bcast2(x, &a.shape, y, &b.shape, |p: i64, q: i64| p.wrapping_sub(q))?,
                Arith::Mul => bcast2(x, &a.shape, y, &b.shape, |p: i64, q: i64| p.wrapping_mul(q))?,
                Arith::Div => {
                    if a40_onnx_plant(4) {
                        bcast2(x, &a.shape, y, &b.shape, |p: i64, q: i64| floor_div_i64(p, q))?
                    } else {
                        bcast2(x, &a.shape, y, &b.shape, |p: i64, q: i64| p.wrapping_div(q))?
                    }
                }
            };
            Ok(Tensor::of_i64(s, o))
        }
        (TensorData::I32(x), TensorData::I32(y)) => {
            if op == Arith::Div && y.iter().any(|&q| q == 0) {
                return Err("onnx: integer division by zero".to_string());
            }
            let (o, s) = match op {
                Arith::Add => bcast2(x, &a.shape, y, &b.shape, |p: i32, q: i32| p.wrapping_add(q))?,
                Arith::Sub => bcast2(x, &a.shape, y, &b.shape, |p: i32, q: i32| p.wrapping_sub(q))?,
                Arith::Mul => bcast2(x, &a.shape, y, &b.shape, |p: i32, q: i32| p.wrapping_mul(q))?,
                Arith::Div => {
                    if a40_onnx_plant(4) {
                        bcast2(x, &a.shape, y, &b.shape, |p: i32, q: i32| floor_div_i32(p, q))?
                    } else {
                        bcast2(x, &a.shape, y, &b.shape, |p: i32, q: i32| p.wrapping_div(q))?
                    }
                }
            };
            Ok(Tensor::of_i32(s, o))
        }
        _ => Err(format!("onnx: this operator needs two inputs of the same type (float32, int64 or int32), got {} and {}", a.type_name(), b.type_name())),
    }
}

/// Pow: float32 base with a float32 or integer exponent, or int64 with int64.
pub(crate) fn pow(a: &Tensor, b: &Tensor) -> R<Tensor> {
    match (&a.data, &b.data) {
        (TensorData::F32(x), TensorData::F32(y)) => {
            let (o, s) = bcast2(x, &a.shape, y, &b.shape, |p: f32, q: f32| p.powf(q))?;
            Ok(Tensor::of_f32(s, o))
        }
        (TensorData::F32(x), TensorData::I64(y)) => {
            let (o, s) = bcast2(x, &a.shape, y, &b.shape, |p: f32, q: i64| p.powf(q as f32))?;
            Ok(Tensor::of_f32(s, o))
        }
        (TensorData::F32(x), TensorData::I32(y)) => {
            let (o, s) = bcast2(x, &a.shape, y, &b.shape, |p: f32, q: i32| p.powf(q as f32))?;
            Ok(Tensor::of_f32(s, o))
        }
        (TensorData::I64(x), TensorData::I64(y)) => {
            if y.iter().any(|&q| q < 0) {
                return Err("onnx: Pow of integers needs exponents that are not negative".to_string());
            }
            let (o, s) = bcast2(x, &a.shape, y, &b.shape, |p: i64, q: i64| p.wrapping_pow(q.min(u32::MAX as i64) as u32))?;
            Ok(Tensor::of_i64(s, o))
        }
        _ => Err(format!("onnx: Pow does not take {} and {}", a.type_name(), b.type_name())),
    }
}

// ------------------------------------------------------------------------------------------------ comparison and logic

#[derive(Clone, Copy)]
pub(crate) enum Cmp {
    Eq,
    Gt,
    Ge,
    Lt,
    Le,
}

fn cmp_vec<T: Copy + PartialOrd>(op: Cmp, x: &[T], xs: &[usize], y: &[T], ys: &[usize]) -> R<(Vec<bool>, Vec<usize>)> {
    match op {
        Cmp::Eq => bcast2(x, xs, y, ys, |p, q| p == q),
        Cmp::Gt => bcast2(x, xs, y, ys, |p, q| p > q),
        Cmp::Ge => bcast2(x, xs, y, ys, |p, q| p >= q),
        Cmp::Lt => bcast2(x, xs, y, ys, |p, q| p < q),
        Cmp::Le => bcast2(x, xs, y, ys, |p, q| p <= q),
    }
}

pub(crate) fn compare(op: Cmp, a: &Tensor, b: &Tensor) -> R<Tensor> {
    let (o, s) = match (&a.data, &b.data) {
        (TensorData::F32(x), TensorData::F32(y)) => cmp_vec(op, x, &a.shape, y, &b.shape)?,
        (TensorData::I64(x), TensorData::I64(y)) => cmp_vec(op, x, &a.shape, y, &b.shape)?,
        (TensorData::I32(x), TensorData::I32(y)) => cmp_vec(op, x, &a.shape, y, &b.shape)?,
        (TensorData::U8(x), TensorData::U8(y)) => cmp_vec(op, x, &a.shape, y, &b.shape)?,
        (TensorData::I8(x), TensorData::I8(y)) => cmp_vec(op, x, &a.shape, y, &b.shape)?,
        (TensorData::Bool(x), TensorData::Bool(y)) => cmp_vec(op, x, &a.shape, y, &b.shape)?,
        _ => return Err(format!("onnx: a comparison needs two inputs of the same type, got {} and {}", a.type_name(), b.type_name())),
    };
    Ok(Tensor::of_bool(s, o))
}

pub(crate) fn and(a: &Tensor, b: &Tensor) -> R<Tensor> {
    let (x, y) = (a.bools()?, b.bools()?);
    let (o, s) = bcast2(x, &a.shape, y, &b.shape, |p: bool, q: bool| p && q)?;
    Ok(Tensor::of_bool(s, o))
}

pub(crate) fn not(a: &Tensor) -> R<Tensor> {
    let x = a.bools()?;
    Ok(Tensor::of_bool(a.shape.clone(), x.iter().map(|&p| !p).collect()))
}

/// Where: `cond ? x : y` with three-way broadcasting.
pub(crate) fn where_op(c: &Tensor, x: &Tensor, y: &Tensor) -> R<Tensor> {
    let cond = c.bools()?;
    let os = bcast_shape(&bcast_shape(&c.shape, &x.shape)?, &y.shape)?;
    let n = checked_numel(&os)?;
    check_bytes(n, 8)?;
    let sc = bstrides(&c.shape, os.len());
    let sx = bstrides(&x.shape, os.len());
    let sy = bstrides(&y.shape, os.len());
    let inv = a40_onnx_plant(18);
    macro_rules! arm {
        ($var:ident, $xs:expr, $ys:expr) => {{
            let mut out = Vec::with_capacity(n);
            bcast_walk(&os, [sc.as_slice(), sx.as_slice(), sy.as_slice()], |_, o| out.push(if cond[o[0]] != inv { $xs[o[1]] } else { $ys[o[2]] }));
            TensorData::$var(out)
        }};
    }
    let data = match (&x.data, &y.data) {
        (TensorData::F32(xs), TensorData::F32(ys)) => arm!(F32, xs, ys),
        (TensorData::I64(xs), TensorData::I64(ys)) => arm!(I64, xs, ys),
        (TensorData::I32(xs), TensorData::I32(ys)) => arm!(I32, xs, ys),
        (TensorData::I8(xs), TensorData::I8(ys)) => arm!(I8, xs, ys),
        (TensorData::U8(xs), TensorData::U8(ys)) => arm!(U8, xs, ys),
        (TensorData::Bool(xs), TensorData::Bool(ys)) => arm!(Bool, xs, ys),
        (TensorData::F16(xs), TensorData::F16(ys)) => arm!(F16, xs, ys),
        _ => return Err(format!("onnx: Where needs two branches of the same type, got {} and {}", x.type_name(), y.type_name())),
    };
    Ok(Tensor { shape: os, data })
}

fn mm_vec<T: Copy + PartialOrd>(x: &[T], xs: &[usize], y: &[T], ys: &[usize], is_max: bool) -> R<(Vec<T>, Vec<usize>)> {
    if is_max {
        bcast2(x, xs, y, ys, |p, q| if q > p { q } else { p })
    } else {
        bcast2(x, xs, y, ys, |p, q| if q < p { q } else { p })
    }
}

fn minmax2(a: &Tensor, b: &Tensor, is_max: bool) -> R<Tensor> {
    match (&a.data, &b.data) {
        (TensorData::F32(x), TensorData::F32(y)) => {
            let (o, s) = mm_vec(x, &a.shape, y, &b.shape, is_max)?;
            Ok(Tensor::of_f32(s, o))
        }
        (TensorData::I64(x), TensorData::I64(y)) => {
            let (o, s) = mm_vec(x, &a.shape, y, &b.shape, is_max)?;
            Ok(Tensor::of_i64(s, o))
        }
        (TensorData::I32(x), TensorData::I32(y)) => {
            let (o, s) = mm_vec(x, &a.shape, y, &b.shape, is_max)?;
            Ok(Tensor::of_i32(s, o))
        }
        _ => Err(format!("onnx: Min and Max need inputs of the same type (float32, int64 or int32), got {} and {}", a.type_name(), b.type_name())),
    }
}

/// Min or Max over any number of inputs.
pub(crate) fn minmax(ins: &[Option<&Tensor>], is_max: bool, op: &str) -> R<Tensor> {
    let ts: Vec<&Tensor> = ins.iter().flatten().copied().collect();
    if ts.is_empty() {
        return Err(format!("onnx: {op} needs at least one input"));
    }
    let mut acc = ts[0].clone();
    for t in &ts[1..] {
        acc = minmax2(&acc, t, is_max)?;
    }
    Ok(acc)
}

/// Clip: the bounds are inputs (opset 11 and later) or attributes (before); a missing bound is infinite.
pub(crate) fn clip(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Clip")?;
    match &x.data {
        TensorData::F32(v) => {
            let lo = match opt(ins, 1) {
                Some(t) => t.scalar_f32()?,
                None => node.float("min", f32::NEG_INFINITY)?,
            };
            let hi = match opt(ins, 2) {
                Some(t) => t.scalar_f32()?,
                None => {
                    if a40_onnx_plant(17) {
                        0.0
                    } else {
                        node.float("max", f32::INFINITY)?
                    }
                }
            };
            Ok(Tensor::of_f32(x.shape.clone(), v.iter().map(|&a| a.max(lo).min(hi)).collect()))
        }
        TensorData::I64(v) => {
            let lo = match opt(ins, 1) {
                Some(t) => t.scalar_i64()?,
                None => i64::MIN,
            };
            let hi = match opt(ins, 2) {
                Some(t) => t.scalar_i64()?,
                None => i64::MAX,
            };
            Ok(Tensor::of_i64(x.shape.clone(), v.iter().map(|&a| a.max(lo).min(hi)).collect()))
        }
        _ => Err(format!("onnx: Clip does not take {}", x.type_name())),
    }
}

pub(crate) fn softmax(node: &Node, x: &Tensor) -> R<Tensor> {
    let v = x.f32s()?;
    let rank = x.shape.len() as i64;
    let mut axis = node.int("axis", -1)?;
    if axis < 0 {
        axis += rank;
    }
    if a40_onnx_plant(6) {
        axis = rank - 1;
    }
    if axis < 0 || axis >= rank {
        return Err("onnx: Softmax: the axis is outside the rank".to_string());
    }
    let ax = axis as usize;
    let outer: usize = x.shape[..ax].iter().product();
    let dim = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut out = vec![0f32; v.len()];
    let block = dim * inner;
    // one outer block: `v` and `out` start at the block
    let one = |v: &[f32], out: &mut [f32]| {
        for i in 0..inner {
            let base = i;
            let mut mx = f32::NEG_INFINITY;
            for k in 0..dim {
                mx = mx.max(v[base + k * inner]);
            }
            let mut sum = 0f32;
            for k in 0..dim {
                let e = (v[base + k * inner] - mx).exp();
                out[base + k * inner] = e;
                sum += e;
            }
            for k in 0..dim {
                out[base + k * inner] /= sum;
            }
        }
    };
    if block > 0 {
        // a70: the blocks are independent, so the threads do not change a bit
        if outer > 1 && v.len() >= 1 << 16 {
            out.par_chunks_mut(block).zip(v.par_chunks(block)).for_each(|(o, x)| one(x, o));
        } else {
            for (o, x) in out.chunks_mut(block).zip(v.chunks(block)) {
                one(x, o);
            }
        }
    }
    Ok(Tensor::of_f32(x.shape.clone(), out))
}

// ------------------------------------------------------------------------------------------------ Cast

trait AsPrim: Copy {
    fn to_f32(self) -> f32;
    fn to_i64(self) -> i64;
    fn to_i32(self) -> i32;
    fn to_i8(self) -> i8;
    fn to_u8(self) -> u8;
    fn to_bool(self) -> bool;
    fn to_f16(self) -> u16;
}

macro_rules! impl_asprim {
    ($($t:ty),*) => {
        $(
            impl AsPrim for $t {
                fn to_f32(self) -> f32 { self as f32 }
                fn to_i64(self) -> i64 { self as i64 }
                fn to_i32(self) -> i32 { self as i32 }
                fn to_i8(self) -> i8 { self as i8 }
                fn to_u8(self) -> u8 { self as u8 }
                fn to_bool(self) -> bool { self != (0 as $t) }
                fn to_f16(self) -> u16 { f32_to_f16_bits(self as f32) }
            }
        )*
    };
}
impl_asprim!(f32, i64, i32, i8, u8);

impl AsPrim for bool {
    fn to_f32(self) -> f32 {
        if self {
            1.0
        } else {
            0.0
        }
    }
    fn to_i64(self) -> i64 {
        self as i64
    }
    fn to_i32(self) -> i32 {
        self as i32
    }
    fn to_i8(self) -> i8 {
        self as i8
    }
    fn to_u8(self) -> u8 {
        self as u8
    }
    fn to_bool(self) -> bool {
        self
    }
    fn to_f16(self) -> u16 {
        f32_to_f16_bits(self.to_f32())
    }
}

/// A float16 value as raw bits.
#[derive(Clone, Copy)]
struct H(u16);

impl AsPrim for H {
    fn to_f32(self) -> f32 {
        f16_bits_to_f32(self.0)
    }
    fn to_i64(self) -> i64 {
        self.to_f32() as i64
    }
    fn to_i32(self) -> i32 {
        self.to_f32() as i32
    }
    fn to_i8(self) -> i8 {
        self.to_f32() as i8
    }
    fn to_u8(self) -> u8 {
        self.to_f32() as u8
    }
    fn to_bool(self) -> bool {
        (self.0 & 0x7fff) != 0
    }
    fn to_f16(self) -> u16 {
        self.0
    }
}

fn cast_vec<S: AsPrim>(v: &[S], to: i32) -> R<TensorData> {
    Ok(match to {
        1 => TensorData::F32(v.iter().map(|&a| a.to_f32()).collect()),
        7 => TensorData::I64(v.iter().map(|&a| a.to_i64()).collect()),
        6 => TensorData::I32(v.iter().map(|&a| a.to_i32()).collect()),
        3 => TensorData::I8(v.iter().map(|&a| a.to_i8()).collect()),
        2 => TensorData::U8(v.iter().map(|&a| a.to_u8()).collect()),
        9 => TensorData::Bool(v.iter().map(|&a| a.to_bool()).collect()),
        10 => TensorData::F16(v.iter().map(|&a| a.to_f16()).collect()),
        // double (11): the interpreter has no float64 type; a value cast to double is kept as float32 (the Kitten TTS graph casts to double and
        // back around the duration arithmetic, where float32 is exact for the small numbers involved)
        11 => TensorData::F32(v.iter().map(|&a| a.to_f32()).collect()),
        _ => return Err(format!("onnx: Cast to element type {to} is not supported")),
    })
}

/// Converts a tensor to the element type `to` (the ONNX type number). Float to integer truncates toward zero.
pub(crate) fn cast_tensor(x: &Tensor, to: i32) -> R<Tensor> {
    check_bytes(x.numel(), 8)?;
    let data = match &x.data {
        TensorData::F32(v) => {
            if a40_onnx_plant(5) && to == 7 {
                TensorData::I64(v.iter().map(|&a| a.round() as i64).collect())
            } else {
                cast_vec(v, to)?
            }
        }
        TensorData::I64(v) => cast_vec(v, to)?,
        TensorData::I32(v) => cast_vec(v, to)?,
        TensorData::I8(v) => cast_vec(v, to)?,
        TensorData::U8(v) => cast_vec(v, to)?,
        TensorData::Bool(v) => cast_vec(v, to)?,
        TensorData::F16(v) => {
            let hs: Vec<H> = v.iter().map(|&b| H(b)).collect();
            cast_vec(&hs, to)?
        }
        TensorData::I4(_) | TensorData::U4(_) => return Err("onnx: 4-bit tensors can only feed DequantizeLinear".to_string()),
    };
    Ok(Tensor { shape: x.shape.clone(), data })
}

pub(crate) fn cast_op(node: &Node, x: &Tensor) -> R<Tensor> {
    let to = node.int("to", 0)?;
    let to = i32::try_from(to).map_err(|_| "onnx: Cast: bad target type".to_string())?;
    cast_tensor(x, to)
}

// ------------------------------------------------------------------------------------------------ constants and shapes

pub(crate) fn constant(node: &Node) -> R<Tensor> {
    if let Some(t) = node.tensor_attr("value")? {
        return Ok(t.clone());
    }
    if let Some(AttrVal::Float(v)) = node.attr("value_float") {
        return Ok(Tensor::of_f32(vec![], vec![*v]));
    }
    if let Some(AttrVal::Int(v)) = node.attr("value_int") {
        return Ok(Tensor::of_i64(vec![], vec![*v]));
    }
    if let Some(AttrVal::Floats(v)) = node.attr("value_floats") {
        return Ok(Tensor::of_f32(vec![v.len()], v.clone()));
    }
    if let Some(AttrVal::Ints(v)) = node.attr("value_ints") {
        return Ok(Tensor::vec_i64(v.clone()));
    }
    Err("onnx: this form of Constant (a string or a sparse value) is not supported".to_string())
}

pub(crate) fn constant_of_shape(node: &Node, shape_t: &Tensor) -> R<Tensor> {
    let shape = to_usize_dims(&shape_t.ints()?, "the ConstantOfShape shape")?;
    let n = checked_numel(&shape)?;
    let default = Tensor::of_f32(vec![1], vec![0.0]);
    let val = node.tensor_attr("value")?.unwrap_or(&default);
    if val.numel() != 1 {
        return Err("onnx: the value of ConstantOfShape must hold one element".to_string());
    }
    check_bytes(n, elem_bytes(&val.data))?;
    let data = match &val.data {
        TensorData::F32(v) => TensorData::F32(vec![v[0]; n]),
        TensorData::I64(v) => TensorData::I64(vec![v[0]; n]),
        TensorData::I32(v) => TensorData::I32(vec![v[0]; n]),
        TensorData::I8(v) => TensorData::I8(vec![v[0]; n]),
        TensorData::U8(v) => TensorData::U8(vec![v[0]; n]),
        TensorData::Bool(v) => TensorData::Bool(vec![v[0]; n]),
        TensorData::F16(v) => TensorData::F16(vec![v[0]; n]),
        _ => return Err("onnx: ConstantOfShape does not take a 4-bit value".to_string()),
    };
    Ok(Tensor { shape, data })
}

pub(crate) fn shape_op(node: &Node, x: &Tensor) -> R<Tensor> {
    let r = x.shape.len() as i64;
    let mut s = node.int("start", 0)?;
    let mut e = node.int("end", r)?;
    if s < 0 {
        s += r;
    }
    if e < 0 {
        e += r;
    }
    s = s.clamp(0, r);
    e = e.clamp(0, r);
    if a40_onnx_plant(24) {
        s = 0;
    }
    let dims: Vec<i64> = if e > s { x.shape[s as usize..e as usize].iter().map(|&d| d as i64).collect() } else { Vec::new() };
    Ok(Tensor::vec_i64(dims))
}

// ------------------------------------------------------------------------------------------------ Gather, Slice and friends

fn gather_vec<T: Clone>(src: &[T], outer: usize, dim: usize, inner: usize, idx: &[usize]) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(outer * idx.len() * inner);
    for o in 0..outer {
        for &i in idx {
            let s = (o * dim + i) * inner;
            out.extend_from_slice(&src[s..s + inner]);
        }
    }
    out
}

pub(crate) fn gather(node: &Node, x: &Tensor, idx: &Tensor) -> R<Tensor> {
    if x.shape.is_empty() {
        return Err("onnx: Gather needs data with at least one dimension".to_string());
    }
    let ax = norm_axis(node.int("axis", 0)?, x.shape.len(), "Gather")?;
    let dim = x.shape[ax];
    let raw = idx.ints()?;
    let mut norm: Vec<usize> = Vec::with_capacity(raw.len());
    for &i in &raw {
        let j = if i < 0 {
            if a40_onnx_plant(7) {
                i.wrapping_neg()
            } else {
                i + dim as i64
            }
        } else {
            i
        };
        if j < 0 || j >= dim as i64 {
            return Err(format!("onnx: Gather index {i} is outside an axis of size {dim}"));
        }
        norm.push(j as usize);
    }
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut shape: Vec<usize> = x.shape[..ax].to_vec();
    shape.extend_from_slice(&idx.shape);
    shape.extend_from_slice(&x.shape[ax + 1..]);
    check_bytes(checked_numel(&shape)?, 8)?;
    let data = mv!(x, v => gather_vec(v, outer, dim, inner, &norm));
    Ok(Tensor { shape, data })
}

/// The first index and the number of elements of a slice of one axis (ONNX Slice rules, clamping included).
fn slice_plan(dim: i64, start: i64, end: i64, step: i64) -> (i64, usize) {
    if dim == 0 {
        return (0, 0);
    }
    let norm = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
    let (s, e) = (norm(start), norm(end));
    if step > 0 {
        let s = s.clamp(0, dim);
        let e = if a40_onnx_plant(3) { e } else { e.clamp(0, dim) };
        let cnt = if e > s { (e - s - 1) / step + 1 } else { 0 };
        (s, cnt as usize)
    } else {
        let s = s.clamp(0, dim - 1);
        let e = if a40_onnx_plant(2) { e.clamp(0, dim) } else { e.clamp(-1, dim - 1) };
        let st = step.checked_neg().unwrap_or(i64::MAX);
        let cnt = if s > e { (s - e - 1) / st + 1 } else { 0 };
        (s, cnt as usize)
    }
}

pub(crate) fn slice(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Slice")?;
    let r = x.shape.len();
    let starts = match opt(ins, 1) {
        Some(t) => t.ints()?,
        None => node.ints("starts")?.ok_or_else(|| "onnx: Slice needs starts".to_string())?,
    };
    let ends = match opt(ins, 2) {
        Some(t) => t.ints()?,
        None => node.ints("ends")?.ok_or_else(|| "onnx: Slice needs ends".to_string())?,
    };
    let axes: Vec<i64> = match opt(ins, 3) {
        Some(t) => t.ints()?,
        None => match node.ints("axes")? {
            Some(a) => a,
            None => (0..starts.len() as i64).collect(),
        },
    };
    let steps: Vec<i64> = match opt(ins, 4) {
        Some(t) => t.ints()?,
        None => vec![1; starts.len()],
    };
    if ends.len() != starts.len() || axes.len() != starts.len() || steps.len() != starts.len() {
        return Err("onnx: Slice: starts, ends, axes and steps must have the same length".to_string());
    }
    let in_strides = c_strides(&x.shape);
    let mut out_shape = x.shape.clone();
    let mut strides = in_strides.clone();
    let mut offset: isize = 0;
    let mut seen = vec![false; r];
    for k in 0..starts.len() {
        let ax = norm_axis(axes[k], r, "Slice")?;
        if seen[ax] {
            return Err("onnx: Slice: an axis is listed twice".to_string());
        }
        seen[ax] = true;
        let step = steps[k];
        if step == 0 {
            return Err("onnx: Slice: a step cannot be 0".to_string());
        }
        let (st, cnt) = slice_plan(x.shape[ax] as i64, starts[k], ends[k], step);
        out_shape[ax] = cnt;
        strides[ax] = if cnt > 1 { in_strides[ax] * step as isize } else { 0 };
        if cnt > 0 {
            offset += st as isize * in_strides[ax];
        }
    }
    check_bytes(checked_numel(&out_shape)?, 8)?;
    let data = mv!(x, v => strided_copy(v, &out_shape, &strides, offset));
    Ok(Tensor { shape: out_shape, data })
}

pub(crate) fn unsqueeze(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Unsqueeze")?;
    let axes = match opt(ins, 1) {
        Some(t) => t.ints()?,
        None => node.ints("axes")?.ok_or_else(|| "onnx: Unsqueeze needs axes".to_string())?,
    };
    let out_rank = x.shape.len() + axes.len();
    let mut is_new = vec![false; out_rank];
    for &a in &axes {
        let base = (if a40_onnx_plant(15) { x.shape.len() } else { out_rank }) as i64;
        let a2 = if a < 0 { a + base } else { a };
        if a2 < 0 || a2 >= out_rank as i64 {
            return Err(format!("onnx: Unsqueeze: axis {a} is outside the output rank {out_rank}"));
        }
        if is_new[a2 as usize] {
            return Err("onnx: Unsqueeze: an axis is listed twice".to_string());
        }
        is_new[a2 as usize] = true;
    }
    let mut it = x.shape.iter();
    let shape: Vec<usize> = (0..out_rank).map(|i| if is_new[i] { 1 } else { it.next().copied().unwrap_or(1) }).collect();
    Ok(with_shape(x, shape))
}

pub(crate) fn squeeze(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Squeeze")?;
    let axes: Option<Vec<i64>> = match opt(ins, 1) {
        Some(t) => Some(t.ints()?),
        None => node.ints("axes")?,
    };
    let r = x.shape.len();
    let mut gone = vec![false; r];
    match axes {
        Some(a) if !a.is_empty() => {
            for &ax in &a {
                let i = norm_axis(ax, r, "Squeeze")?;
                if x.shape[i] != 1 {
                    return Err(format!("onnx: Squeeze: axis {ax} has size {}, not 1", x.shape[i]));
                }
                gone[i] = true;
            }
        }
        _ => {
            for i in 0..r {
                gone[i] = x.shape[i] == 1;
            }
        }
    }
    let shape: Vec<usize> = (0..r).filter(|&i| !gone[i]).map(|i| x.shape[i]).collect();
    Ok(with_shape(x, shape))
}

pub(crate) fn reshape(node: &Node, x: &Tensor, spec_t: &Tensor) -> R<Tensor> {
    let spec = spec_t.ints()?;
    let allow_zero = node.int("allowzero", 0)? != 0;
    let total = x.numel();
    let mut shape: Vec<usize> = Vec::with_capacity(spec.len());
    let mut infer: Option<usize> = None;
    let mut known: usize = 1;
    for (i, &d) in spec.iter().enumerate() {
        let v: i64 = if d == 0 && !allow_zero && !a40_onnx_plant(8) {
            *x.shape.get(i).ok_or_else(|| "onnx: Reshape: a 0 in the shape has no input dimension to copy".to_string())? as i64
        } else {
            d
        };
        if v == -1 {
            if infer.is_some() {
                return Err("onnx: Reshape: only one dimension can be -1".to_string());
            }
            infer = Some(i);
            shape.push(1);
        } else if v < 0 {
            return Err("onnx: Reshape: a dimension is negative".to_string());
        } else {
            let u = usize::try_from(v).map_err(|_| "onnx: Reshape: a dimension is too large".to_string())?;
            known = known.checked_mul(u).ok_or_else(|| "onnx: Reshape: the shape is too large".to_string())?;
            shape.push(u);
        }
    }
    if let Some(i) = infer {
        if known == 0 || total % known != 0 {
            return Err(format!("onnx: Reshape: {total} elements do not fit the shape {spec:?}"));
        }
        shape[i] = total / known;
    } else if known != total {
        return Err(format!("onnx: Reshape: {total} elements do not fit the shape {spec:?}"));
    }
    Ok(with_shape(x, shape))
}

pub(crate) fn transpose(node: &Node, x: &Tensor) -> R<Tensor> {
    let r = x.shape.len();
    let mut perm: Vec<usize> = match node.ints("perm")? {
        Some(p) => {
            if p.len() != r {
                return Err("onnx: Transpose: perm must list every dimension".to_string());
            }
            let mut out = Vec::with_capacity(r);
            for &a in &p {
                out.push(norm_axis(a, r, "Transpose")?);
            }
            out
        }
        None => (0..r).rev().collect(),
    };
    let mut seen = vec![false; r];
    for &a in &perm {
        if seen[a] {
            return Err("onnx: Transpose: perm lists an axis twice".to_string());
        }
        seen[a] = true;
    }
    if a40_onnx_plant(19) {
        let mut inv = vec![0usize; r];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        perm = inv;
    }
    let in_strides = c_strides(&x.shape);
    let out_shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let strides: Vec<isize> = perm.iter().map(|&p| in_strides[p]).collect();
    let data = mv!(x, v => strided_copy(v, &out_shape, &strides, 0));
    Ok(Tensor { shape: out_shape, data })
}

fn concat_vec<T: Clone>(parts: &[&[T]], chunks: &[usize], outer: usize) -> Vec<T> {
    let total: usize = chunks.iter().sum::<usize>() * outer;
    let mut out: Vec<T> = Vec::with_capacity(total);
    for o in 0..outer {
        for (p, &c) in parts.iter().zip(chunks.iter()) {
            out.extend_from_slice(&p[o * c..(o + 1) * c]);
        }
    }
    out
}

pub(crate) fn concat(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let ts: Vec<&Tensor> = ins.iter().flatten().copied().collect();
    if ts.is_empty() {
        return Err("onnx: Concat needs at least one input".to_string());
    }
    let axis: i64 = match node.attr("axis") {
        Some(AttrVal::Int(a)) => *a,
        _ => return Err("onnx: Concat needs the attribute axis".to_string()),
    };
    concat_axis(&ts, axis)
}

/// Joins tensors along an existing axis (negative counts from the end): the body of Concat and of ConcatFromSequence.
pub(crate) fn concat_axis(ts: &[&Tensor], axis: i64) -> R<Tensor> {
    if ts.is_empty() {
        return Err("onnx: Concat needs at least one input".to_string());
    }
    let rank = ts[0].shape.len();
    let mut axis = axis;
    if axis < 0 && !a40_onnx_plant(21) {
        axis += rank as i64;
    }
    if axis < 0 || axis >= rank as i64 {
        return Err("onnx: Concat: the axis is outside the rank".to_string());
    }
    let ax = axis as usize;
    let mut out_shape = ts[0].shape.clone();
    let mut total_axis = 0usize;
    for t in ts {
        if t.shape.len() != rank || t.type_name() != ts[0].type_name() {
            return Err("onnx: Concat needs inputs of the same rank and type".to_string());
        }
        for d in 0..rank {
            if d != ax && t.shape[d] != ts[0].shape[d] {
                return Err("onnx: Concat: the inputs differ in a dimension other than the axis".to_string());
            }
        }
        total_axis = total_axis.checked_add(t.shape[ax]).ok_or_else(|| "onnx: Concat: the result is too large".to_string())?;
    }
    out_shape[ax] = total_axis;
    check_bytes(checked_numel(&out_shape)?, 8)?;
    let outer: usize = out_shape[..ax].iter().product();
    let inner: usize = out_shape[ax + 1..].iter().product();
    let chunks: Vec<usize> = ts.iter().map(|t| t.shape[ax] * inner).collect();
    macro_rules! arm {
        ($var:ident) => {{
            let mut parts: Vec<&[_]> = Vec::with_capacity(ts.len());
            for t in ts {
                match &t.data {
                    TensorData::$var(v) => parts.push(v.as_slice()),
                    _ => return Err("onnx: Concat needs inputs of the same type".to_string()),
                }
            }
            TensorData::$var(concat_vec(&parts, &chunks, outer))
        }};
    }
    let data = match &ts[0].data {
        TensorData::F32(_) => arm!(F32),
        TensorData::I64(_) => arm!(I64),
        TensorData::I32(_) => arm!(I32),
        TensorData::I8(_) => arm!(I8),
        TensorData::U8(_) => arm!(U8),
        TensorData::Bool(_) => arm!(Bool),
        TensorData::F16(_) => arm!(F16),
        _ => return Err("onnx: Concat does not take 4-bit tensors".to_string()),
    };
    Ok(Tensor { shape: out_shape, data })
}

pub(crate) fn expand(x: &Tensor, shape_t: &Tensor) -> R<Tensor> {
    let target = to_usize_dims(&shape_t.ints()?, "the Expand shape")?;
    let os = bcast_shape(&x.shape, &target)?;
    check_bytes(checked_numel(&os)?, 8)?;
    let strides: Vec<isize> = bstrides(&x.shape, os.len()).iter().map(|&s| s as isize).collect();
    let data = mv!(x, v => strided_copy(v, &os, &strides, 0));
    Ok(Tensor { shape: os, data })
}

pub(crate) fn range(a: &Tensor, b: &Tensor, c: &Tensor) -> R<Tensor> {
    if a.numel() != 1 || b.numel() != 1 || c.numel() != 1 {
        return Err("onnx: Range takes three scalars".to_string());
    }
    match (&a.data, &b.data, &c.data) {
        (TensorData::F32(s), TensorData::F32(l), TensorData::F32(d)) => {
            let (s, l, d) = (s[0], l[0], d[0]);
            if d == 0.0 {
                return Err("onnx: Range: the delta cannot be 0".to_string());
            }
            let q = (l - s) / d;
            let cnt = if a40_onnx_plant(20) { q.floor() } else { q.ceil() };
            let n = if cnt.is_finite() && cnt > 0.0 { cnt as usize } else { 0 };
            check_bytes(n, 4)?;
            Ok(Tensor::of_f32(vec![n], (0..n).map(|i| s + i as f32 * d).collect()))
        }
        (TensorData::I64(s), TensorData::I64(l), TensorData::I64(d)) => {
            let (s, l, d) = (s[0], l[0], d[0]);
            if d == 0 {
                return Err("onnx: Range: the delta cannot be 0".to_string());
            }
            let span = l.checked_sub(s).ok_or_else(|| "onnx: Range: the limits are too far apart".to_string())?;
            let n: i64 = if a40_onnx_plant(20) {
                if (d > 0 && span > 0) || (d < 0 && span < 0) {
                    span / d
                } else {
                    0
                }
            } else if d > 0 {
                if span > 0 {
                    (span - 1) / d + 1
                } else {
                    0
                }
            } else if span < 0 {
                (-(span + 1)) / d.checked_neg().unwrap_or(i64::MAX) + 1
            } else {
                0
            };
            let n = usize::try_from(n).unwrap_or(0);
            check_bytes(n, 8)?;
            Ok(Tensor::of_i64(vec![n], (0..n as i64).map(|i| s.wrapping_add(i.wrapping_mul(d))).collect()))
        }
        _ => Err("onnx: Range takes float32 or int64 scalars of one type".to_string()),
    }
}

fn cumsum_vec<T: Copy + Default + std::ops::Add<Output = T>>(v: &[T], outer: usize, dim: usize, inner: usize, exclusive: bool, reverse: bool) -> Vec<T> {
    let mut out = vec![T::default(); v.len()];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * dim * inner + i;
            let mut acc = T::default();
            for step in 0..dim {
                let k = if reverse { dim - 1 - step } else { step };
                let idx = base + k * inner;
                if exclusive {
                    out[idx] = acc;
                    acc = acc + v[idx];
                } else {
                    acc = acc + v[idx];
                    out[idx] = acc;
                }
            }
        }
    }
    out
}

pub(crate) fn cumsum(node: &Node, x: &Tensor, axis_t: &Tensor) -> R<Tensor> {
    let ax = norm_axis(axis_t.scalar_i64()?, x.shape.len(), "CumSum")?;
    let exclusive = node.int("exclusive", 0)? != 0 && !a40_onnx_plant(9);
    let reverse = node.int("reverse", 0)? != 0 && !a40_onnx_plant(10);
    let outer: usize = x.shape[..ax].iter().product();
    let dim = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let data = match &x.data {
        TensorData::F32(v) => TensorData::F32(cumsum_vec(v, outer, dim, inner, exclusive, reverse)),
        TensorData::I64(v) => TensorData::I64(cumsum_vec(v, outer, dim, inner, exclusive, reverse)),
        TensorData::I32(v) => TensorData::I32(cumsum_vec(v, outer, dim, inner, exclusive, reverse)),
        _ => return Err(format!("onnx: CumSum does not take {}", x.type_name())),
    };
    Ok(Tensor { shape: x.shape.clone(), data })
}

// ------------------------------------------------------------------------------------------------ reductions

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Red {
    Mean,
    Sum,
    Max,
    Prod,
}

fn reduce_vec<T: Copy>(src: &[T], shape: &[usize], keep_shape: &[usize], init: T, f: impl Fn(T, T) -> T) -> Vec<T> {
    let out_n: usize = keep_shape.iter().product();
    let mut acc = vec![init; out_n];
    let st = bstrides(keep_shape, shape.len());
    bcast_walk(shape, [st.as_slice()], |flat, o| {
        let a = &mut acc[o[0]];
        *a = f(*a, src[flat]);
    });
    acc
}

pub(crate) fn reduce(node: &Node, ins: &[Option<&Tensor>], kind: Red) -> R<Tensor> {
    let x = need(ins, 0, "Reduce")?;
    let rank = x.shape.len();
    let keep = node.int("keepdims", 1)? != 0 || a40_onnx_plant(16);
    let noop = node.int("noop_with_empty_axes", 0)? != 0;
    let axes_raw: Option<Vec<i64>> = match opt(ins, 1) {
        Some(t) => Some(t.ints()?),
        None => node.ints("axes")?,
    };
    let mut reduced = vec![false; rank];
    match axes_raw {
        Some(a) if !a.is_empty() => {
            for &ax in &a {
                reduced[norm_axis(ax, rank, "Reduce")?] = true;
            }
        }
        _ => {
            if noop {
                return Ok(x.clone());
            }
            for r in reduced.iter_mut() {
                *r = true;
            }
        }
    }
    let keep_shape: Vec<usize> = (0..rank).map(|i| if reduced[i] { 1 } else { x.shape[i] }).collect();
    let out_shape: Vec<usize> = if keep { keep_shape.clone() } else { (0..rank).filter(|&i| !reduced[i]).map(|i| x.shape[i]).collect() };
    let count: usize = (0..rank).filter(|&i| reduced[i]).map(|i| x.shape[i]).product();
    match &x.data {
        TensorData::F32(v) => {
            let acc = match kind {
                Red::Max => reduce_vec(v, &x.shape, &keep_shape, f32::NEG_INFINITY, |a, b| if b > a { b } else { a }),
                Red::Prod => reduce_vec(v, &x.shape, &keep_shape, 1.0f32, |a, b| a * b),
                _ => reduce_vec(v, &x.shape, &keep_shape, 0.0f32, |a, b| a + b),
            };
            let out: Vec<f32> = if kind == Red::Mean { acc.iter().map(|&s| s / count as f32).collect() } else { acc };
            Ok(Tensor::of_f32(out_shape, out))
        }
        TensorData::I64(v) => {
            let out = match kind {
                Red::Max => reduce_vec(v, &x.shape, &keep_shape, i64::MIN, |a, b| if b > a { b } else { a }),
                Red::Sum => reduce_vec(v, &x.shape, &keep_shape, 0i64, |a, b| a.wrapping_add(b)),
                Red::Prod => reduce_vec(v, &x.shape, &keep_shape, if a41_canora_plant(18) { 0i64 } else { 1i64 }, |a, b| a.wrapping_mul(b)),
                Red::Mean => return Err("onnx: ReduceMean does not take int64".to_string()),
            };
            Ok(Tensor::of_i64(out_shape, out))
        }
        TensorData::I32(v) => {
            let out = match kind {
                Red::Max => reduce_vec(v, &x.shape, &keep_shape, i32::MIN, |a, b| if b > a { b } else { a }),
                Red::Sum => reduce_vec(v, &x.shape, &keep_shape, 0i32, |a, b| a.wrapping_add(b)),
                Red::Prod => reduce_vec(v, &x.shape, &keep_shape, 1i32, |a, b| a.wrapping_mul(b)),
                Red::Mean => return Err("onnx: ReduceMean does not take int32".to_string()),
            };
            Ok(Tensor::of_i32(out_shape, out))
        }
        _ => Err(format!("onnx: a reduction does not take {}", x.type_name())),
    }
}

// ------------------------------------------------------------------------------------------------ MatMul and Gemm

/// `c += a (m x k) * b (k x n)`; `c` must start zeroed. The same bits whatever the thread count.
fn mm_kernel(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m == 0 || n == 0 {
        return;
    }
    // a70: the same bits, faster on large matrices
    if super::mm_fast::worth_it(m, k, n) {
        return super::mm_fast::mm_blocked(a, b, c, m, k, n);
    }
    mm_plain(a, b, c, m, k, n)
}

/// The plain loop: the reference of the blocked one.
pub(crate) fn mm_plain(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let row = |i: usize, crow: &mut [f32]| {
        let arow = &a[i * k..(i + 1) * k];
        for (p, &av) in arow.iter().enumerate() {
            let brow = &b[p * n..(p + 1) * n];
            for (cv, &bv) in crow.iter_mut().zip(brow.iter()) {
                *cv += av * bv;
            }
        }
    };
    if m > 1 && m.saturating_mul(k).saturating_mul(n) >= (1 << 22) {
        c.par_chunks_mut(n).enumerate().for_each(|(i, crow)| row(i, crow));
    } else {
        for (i, crow) in c.chunks_mut(n).enumerate() {
            row(i, crow);
        }
    }
}

pub(crate) fn matmul(a: &Tensor, b: &Tensor) -> R<Tensor> {
    let av = a.f32s()?;
    let bv = b.f32s()?;
    if a.shape.is_empty() || b.shape.is_empty() {
        return Err("onnx: MatMul does not take scalars".to_string());
    }
    let a_vec = a.shape.len() == 1;
    let b_vec = b.shape.len() == 1;
    let ash: Vec<usize> = if a_vec { vec![1, a.shape[0]] } else { a.shape.clone() };
    let bsh: Vec<usize> = if b_vec { vec![b.shape[0], 1] } else { b.shape.clone() };
    let (ra, rb) = (ash.len(), bsh.len());
    let (m, k) = (ash[ra - 2], ash[ra - 1]);
    let (k2, n) = (bsh[rb - 2], bsh[rb - 1]);
    if k != k2 {
        return Err(format!("onnx: MatMul: the shapes {:?} and {:?} do not match", a.shape, b.shape));
    }
    let batch = bcast_shape(&ash[..ra - 2], &bsh[..rb - 2])?;
    let nb = checked_numel(&batch)?;
    let out_elems = nb.checked_mul(m).and_then(|v| v.checked_mul(n)).ok_or_else(|| "onnx: MatMul: the result is too large".to_string())?;
    check_bytes(out_elems, 4)?;
    let sa: Vec<usize> = bstrides(&ash[..ra - 2], batch.len()).iter().map(|s| s * m * k).collect();
    let sb: Vec<usize> = bstrides(&bsh[..rb - 2], batch.len()).iter().map(|s| s * k * n).collect();
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(nb);
    bcast_walk(&batch, [sa.as_slice(), sb.as_slice()], |_, o| pairs.push((o[0], if a40_onnx_plant(23) { 0 } else { o[1] })));
    let mut out = vec![0f32; out_elems];
    for (bi, &(oa, ob)) in pairs.iter().enumerate() {
        mm_kernel(&av[oa..oa + m * k], &bv[ob..ob + k * n], &mut out[bi * m * n..(bi + 1) * m * n], m, k, n);
    }
    let mut shape = batch;
    if !a_vec {
        shape.push(m);
    }
    if !b_vec {
        shape.push(n);
    }
    Ok(Tensor::of_f32(shape, out))
}

fn transpose2(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = v[r * cols + c];
        }
    }
    out
}

pub(crate) fn gemm(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let a = need(ins, 0, "Gemm")?;
    let b = need(ins, 1, "Gemm")?;
    let c = opt(ins, 2);
    let alpha = node.float("alpha", 1.0)?;
    let beta = node.float("beta", 1.0)?;
    let ta = node.int("transA", 0)? != 0;
    let tb = node.int("transB", 0)? != 0 && !a40_onnx_plant(22);
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err("onnx: Gemm needs two matrices".to_string());
    }
    let av = a.f32s()?;
    let bv = b.f32s()?;
    let (m, k) = if ta { (a.shape[1], a.shape[0]) } else { (a.shape[0], a.shape[1]) };
    let (k2, n) = if tb { (b.shape[1], b.shape[0]) } else { (b.shape[0], b.shape[1]) };
    if k != k2 {
        return Err(format!("onnx: Gemm: the shapes {:?} and {:?} do not match", a.shape, b.shape));
    }
    check_bytes(m.checked_mul(n).ok_or_else(|| "onnx: Gemm: the result is too large".to_string())?, 4)?;
    let a2: Cow<[f32]> = if ta { Cow::Owned(transpose2(av, a.shape[0], a.shape[1])) } else { Cow::Borrowed(av) };
    let b2: Cow<[f32]> = if tb { Cow::Owned(transpose2(bv, b.shape[0], b.shape[1])) } else { Cow::Borrowed(bv) };
    let mut out = vec![0f32; m * n];
    mm_kernel(&a2, &b2, &mut out, m, k, n);
    if alpha != 1.0 {
        for v in out.iter_mut() {
            *v *= alpha;
        }
    }
    if let Some(ct) = c {
        let cv = ct.f32s()?;
        if ct.shape.len() > 2 || bcast_shape(&ct.shape, &[m, n])? != vec![m, n] {
            return Err(format!("onnx: Gemm: C of shape {:?} does not broadcast to [{m}, {n}]", ct.shape));
        }
        let sc = bstrides(&ct.shape, 2);
        bcast_walk(&[m, n], [sc.as_slice()], |flat, o| out[flat] += beta * cv[o[0]]);
    }
    Ok(Tensor::of_f32(vec![m, n], out))
}

// ------------------------------------------------------------------------------------------------ RandomNormalLike

pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Normal noise of the shape of the input. The generator is documented so the output is reproducible: the state starts at
/// `seed XOR (node index * 0xD1B54A32D192ED03)`, each uniform comes from SplitMix64 as `((u >> 11) + 0.5) / 2^53`, and Box-Muller turns
/// each pair of uniforms into two numbers (cos first, then sin). The seed attribute of the node is ignored: the seed of the run decides.
pub(crate) fn random_normal_like(node: &Node, x: &Tensor, ctx: &Ctx) -> R<Tensor> {
    let mean = node.float("mean", 0.0)?;
    let scale = node.float("scale", 1.0)?;
    // dtype 1 = float32, 10 = float16; without the attribute the output has the type of the input
    let to16 = match node.attr("dtype") {
        Some(AttrVal::Int(1)) => false,
        Some(AttrVal::Int(10)) => true,
        Some(_) => return Err("onnx: RandomNormalLike only makes float32 or float16".to_string()),
        None => match &x.data {
            TensorData::F16(_) => true,
            _ => false,
        },
    };
    let n = x.numel();
    check_bytes(n, 4)?;
    let seed = if a40_onnx_plant(13) { 0 } else { ctx.seed };
    let mut st = seed ^ (ctx.index as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let unit = 1.0 / 9_007_199_254_740_992.0f64;
    let mut out: Vec<f32> = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((splitmix64(&mut st) >> 11) as f64 + 0.5) * unit;
        let u2 = ((splitmix64(&mut st) >> 11) as f64 + 0.5) * unit;
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push(mean + scale * (r * th.cos()) as f32);
        if out.len() < n {
            out.push(mean + scale * (r * th.sin()) as f32);
        }
    }
    if to16 {
        return Ok(Tensor { shape: x.shape.clone(), data: TensorData::F16(out.iter().map(|&v| f32_to_f16_bits(v)).collect()) });
    }
    Ok(Tensor::of_f32(x.shape.clone(), out))
}
