//! Tests only (fork T1a): WRITES tiny ONNX files as bytes, so no test needs a real model. It is a serializer for the same subset
//! `proto.rs` reads, written separately (different code shape), plus helpers to build tensors and to run a one-operator model.
//! The other forks (the TTS engine tests) may use it too.

use std::sync::atomic::AtomicBool;

use super::session::Session;
use super::types::{Tensor, TensorData};

pub(crate) fn varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn key(out: &mut Vec<u8>, field: u32, wire: u32) {
    varint(out, ((field as u64) << 3) | wire as u64);
}

pub(crate) fn put_varint(out: &mut Vec<u8>, field: u32, v: u64) {
    key(out, field, 0);
    varint(out, v);
}

pub(crate) fn put_bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
    key(out, field, 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

pub(crate) fn put_str(out: &mut Vec<u8>, field: u32, s: &str) {
    put_bytes(out, field, s.as_bytes());
}

fn put_f32(out: &mut Vec<u8>, field: u32, v: f32) {
    key(out, field, 5);
    out.extend_from_slice(&v.to_le_bytes());
}

/// A `TensorProto` with raw data (dims packed).
pub(crate) fn tensor_bytes(name: &str, t: &Tensor) -> Vec<u8> {
    let mut o = Vec::new();
    if !t.shape.is_empty() {
        let mut d = Vec::new();
        for &x in &t.shape {
            varint(&mut d, x as u64);
        }
        put_bytes(&mut o, 1, &d);
    }
    put_varint(&mut o, 2, t.elem_type() as u64);
    if !name.is_empty() {
        put_str(&mut o, 8, name);
    }
    let raw: Vec<u8> = match &t.data {
        TensorData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorData::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorData::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorData::I8(v) => v.iter().map(|&x| x as u8).collect(),
        TensorData::U8(v) => v.clone(),
        TensorData::Bool(v) => v.iter().map(|&b| b as u8).collect(),
        TensorData::F16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorData::I4(v) | TensorData::U4(v) => v.clone(),
    };
    put_bytes(&mut o, 9, &raw);
    o
}

/// An attribute of a node.
pub(crate) enum A {
    I(&'static str, i64),
    F(&'static str, f32),
    Is(&'static str, Vec<i64>),
    S(&'static str, &'static str),
    Ss(&'static str, Vec<&'static str>),
    T(&'static str, Tensor),
    /// A graph attribute (a sub-graph written by `subgraph`).
    G(&'static str, Vec<u8>),
}

fn attr_bytes(a: &A) -> Vec<u8> {
    let mut o = Vec::new();
    match a {
        A::I(n, v) => {
            put_str(&mut o, 1, n);
            put_varint(&mut o, 3, *v as u64);
            put_varint(&mut o, 20, 2);
        }
        A::F(n, v) => {
            put_str(&mut o, 1, n);
            put_f32(&mut o, 2, *v);
            put_varint(&mut o, 20, 1);
        }
        A::Is(n, v) => {
            put_str(&mut o, 1, n);
            for x in v {
                put_varint(&mut o, 8, *x as u64);
            }
            put_varint(&mut o, 20, 7);
        }
        A::S(n, v) => {
            put_str(&mut o, 1, n);
            put_str(&mut o, 4, v);
            put_varint(&mut o, 20, 3);
        }
        A::Ss(n, v) => {
            put_str(&mut o, 1, n);
            for s in v {
                put_str(&mut o, 9, s);
            }
            put_varint(&mut o, 20, 8);
        }
        A::T(n, t) => {
            put_str(&mut o, 1, n);
            put_bytes(&mut o, 5, &tensor_bytes("", t));
            put_varint(&mut o, 20, 4);
        }
        A::G(n, g) => {
            put_str(&mut o, 1, n);
            put_bytes(&mut o, 6, g);
            put_varint(&mut o, 20, 5);
        }
    }
    o
}

fn value_info(name: &str, elem: i32, dims: Option<&[i64]>) -> Vec<u8> {
    let mut tt = Vec::new();
    put_varint(&mut tt, 1, elem as u64);
    if let Some(ds) = dims {
        let mut shape = Vec::new();
        for &d in ds {
            let mut dim = Vec::new();
            if d >= 0 {
                put_varint(&mut dim, 1, d as u64);
            } else {
                put_str(&mut dim, 2, "n");
            }
            put_bytes(&mut shape, 1, &dim);
        }
        put_bytes(&mut tt, 2, &shape);
    }
    let mut ty = Vec::new();
    put_bytes(&mut ty, 1, &tt);
    let mut vi = Vec::new();
    put_str(&mut vi, 1, name);
    put_bytes(&mut vi, 2, &ty);
    vi
}

/// A `NodeProto`.
pub(crate) fn node_bytes(name: &str, domain: &str, op: &str, ins: &[&str], outs: &[&str], attrs: &[A]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in ins {
        put_str(&mut n, 1, i);
    }
    for o in outs {
        put_str(&mut n, 2, o);
    }
    put_str(&mut n, 3, name);
    put_str(&mut n, 4, op);
    for a in attrs {
        put_bytes(&mut n, 5, &attr_bytes(a));
    }
    if !domain.is_empty() {
        put_str(&mut n, 7, domain);
    }
    n
}

/// One node of a sub-graph: operator, inputs, outputs, attributes.
pub(crate) type SgNode<'a> = (&'a str, Vec<&'a str>, Vec<&'a str>, Vec<A>);

/// A `GraphProto` for a graph attribute (the body of a Loop, a branch of an If): its nodes IN THE ORDER GIVEN, initializers, the typed
/// inputs (name, element type; 0 = untyped) and the output names.
pub(crate) fn subgraph(nodes: &[SgNode<'_>], inits: &[(&str, Tensor)], ins: &[(&str, i32)], outs: &[&str]) -> Vec<u8> {
    let mut g = Vec::new();
    for (k, (op, i, o, a)) in nodes.iter().enumerate() {
        put_bytes(&mut g, 1, &node_bytes(&format!("s{k}"), "", op, i, o, a));
    }
    put_str(&mut g, 2, "sg");
    for (n, t) in inits {
        put_bytes(&mut g, 5, &tensor_bytes(n, t));
    }
    for (n, et) in ins {
        put_bytes(&mut g, 11, &value_info(n, *et, None));
    }
    for o in outs {
        put_bytes(&mut g, 12, &value_info(o, 0, None));
    }
    g
}

/// The model builder. Every method returns the builder, so a model reads as one chain.
pub(crate) struct Mb {
    opset: i64,
    extra: Vec<(String, i64)>,
    nodes: Vec<Vec<u8>>,
    inits: Vec<Vec<u8>>,
    ins: Vec<Vec<u8>>,
    outs: Vec<Vec<u8>>,
}

impl Mb {
    pub(crate) fn new(opset: i64) -> Mb {
        Mb { opset, extra: Vec::new(), nodes: Vec::new(), inits: Vec::new(), ins: Vec::new(), outs: Vec::new() }
    }

    /// An import of another domain (e.g. `com.microsoft`).
    pub(crate) fn opset_domain(mut self, d: &str, v: i64) -> Mb {
        self.extra.push((d.to_string(), v));
        self
    }

    /// A graph input with a declared element type and shape (a negative dimension is dynamic).
    pub(crate) fn input(mut self, name: &str, elem_type: i32, dims: &[i64]) -> Mb {
        self.ins.push(value_info(name, elem_type, Some(dims)));
        self
    }

    /// A graph input declared without a shape.
    pub(crate) fn input_untyped(mut self, name: &str, elem_type: i32) -> Mb {
        self.ins.push(value_info(name, elem_type, None));
        self
    }

    pub(crate) fn output(mut self, name: &str) -> Mb {
        self.outs.push(value_info(name, 0, None));
        self
    }

    pub(crate) fn init(mut self, name: &str, t: &Tensor) -> Mb {
        self.inits.push(tensor_bytes(name, t));
        self
    }

    /// An initializer given as bytes already (for malformed-file tests).
    pub(crate) fn init_bytes(mut self, bytes: Vec<u8>) -> Mb {
        self.inits.push(bytes);
        self
    }

    pub(crate) fn node(self, op: &str, ins: &[&str], outs: &[&str], attrs: &[A]) -> Mb {
        self.node_dom("", op, ins, outs, attrs)
    }

    pub(crate) fn node_dom(mut self, domain: &str, op: &str, ins: &[&str], outs: &[&str], attrs: &[A]) -> Mb {
        let n = node_bytes(&format!("n{}", self.nodes.len()), domain, op, ins, outs, attrs);
        self.nodes.push(n);
        self
    }

    pub(crate) fn build(&self) -> Vec<u8> {
        let mut g = Vec::new();
        for n in &self.nodes {
            put_bytes(&mut g, 1, n);
        }
        put_str(&mut g, 2, "g");
        for i in &self.inits {
            put_bytes(&mut g, 5, i);
        }
        for i in &self.ins {
            put_bytes(&mut g, 11, i);
        }
        for o in &self.outs {
            put_bytes(&mut g, 12, o);
        }
        let mut m = Vec::new();
        put_varint(&mut m, 1, 8);
        put_str(&mut m, 2, "testkit");
        put_bytes(&mut m, 7, &g);
        let mut os = Vec::new();
        put_str(&mut os, 1, "");
        put_varint(&mut os, 2, self.opset as u64);
        put_bytes(&mut m, 8, &os);
        for (d, v) in &self.extra {
            let mut e = Vec::new();
            put_str(&mut e, 1, d);
            put_varint(&mut e, 2, *v as u64);
            put_bytes(&mut m, 8, &e);
        }
        m
    }
}

// ------------------------------------------------------------------------------------------------ tensors and one-op runs

pub(crate) fn f32t(shape: &[usize], v: &[f32]) -> Tensor {
    Tensor::new(shape.to_vec(), TensorData::F32(v.to_vec())).expect("a valid float tensor")
}

pub(crate) fn i64t(shape: &[usize], v: &[i64]) -> Tensor {
    Tensor::new(shape.to_vec(), TensorData::I64(v.to_vec())).expect("a valid int64 tensor")
}

pub(crate) fn i32t(shape: &[usize], v: &[i32]) -> Tensor {
    Tensor::new(shape.to_vec(), TensorData::I32(v.to_vec())).expect("a valid int32 tensor")
}

pub(crate) fn boolt(shape: &[usize], v: &[bool]) -> Tensor {
    Tensor::new(shape.to_vec(), TensorData::Bool(v.to_vec())).expect("a valid bool tensor")
}

/// A model with one operator: the given tensors are graph inputs `i0`, `i1`, ... (a `None` is an empty optional input) and the
/// outputs are `o0` ... Runs it with the seed 7 and returns the outputs.
pub(crate) fn run_op(op: &str, opset: i64, attrs: &[A], ins: &[Option<Tensor>], n_out: usize) -> Result<Vec<Tensor>, String> {
    run_op_seed(op, opset, attrs, ins, n_out, 7)
}

pub(crate) fn run_op_seed(op: &str, opset: i64, attrs: &[A], ins: &[Option<Tensor>], n_out: usize, seed: u64) -> Result<Vec<Tensor>, String> {
    let mut mb = Mb::new(opset);
    let mut names: Vec<String> = Vec::new();
    for (k, t) in ins.iter().enumerate() {
        match t {
            Some(t) => {
                let nm = format!("i{k}");
                let dims: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
                mb = mb.input(&nm, t.elem_type(), &dims);
                names.push(nm);
            }
            None => names.push(String::new()),
        }
    }
    let out_names: Vec<String> = (0..n_out).map(|k| format!("o{k}")).collect();
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let out_refs: Vec<&str> = out_names.iter().map(|s| s.as_str()).collect();
    mb = mb.node(op, &name_refs, &out_refs, attrs);
    for o in &out_names {
        mb = mb.output(o);
    }
    let session = Session::from_bytes(&mb.build())?;
    let feed: Vec<(String, Tensor)> = ins.iter().enumerate().filter_map(|(k, t)| t.as_ref().map(|t| (format!("i{k}"), t.clone()))).collect();
    let feed_refs: Vec<(&str, Tensor)> = feed.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
    let cancel = AtomicBool::new(false);
    let outs = session.run(&feed_refs, seed, &cancel)?;
    Ok(outs.into_iter().map(|(_, t)| t).collect())
}

/// The first output of `run_op` for the common case of one output.
pub(crate) fn run1(op: &str, opset: i64, attrs: &[A], ins: &[Option<Tensor>]) -> Result<Tensor, String> {
    run_op(op, opset, attrs, ins, 1).map(|mut v| v.remove(0))
}
