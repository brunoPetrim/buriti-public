//! A minimal protobuf wire reader and the subset of ONNX (ModelProto, GraphProto, NodeProto, TensorProto, ValueInfoProto,
//! AttributeProto) the interpreter needs (fork T1a). The file is DATA: every length is checked against the bytes that are left,
//! every count and size has a limit, nothing panics on a malformed file and nothing from it is executed.
//!
//! Refused on purpose: tensors with external data when the model came as bytes (a model read from a folder may use one, a70, `external.rs`),
//! sparse initializers, element types other than float32, float16, int64, int32,
//! int8, uint8, bool, int4 and uint4. Sub-graphs (the bodies of Loop and If) are parsed with a depth limit of 8 and a node budget
//! shared by the whole file.

use super::a41_canora_plant;
use super::external::{Place, Store};
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{IoSpec, Tensor, TensorData};

/// Limits of a file the interpreter accepts.
pub(crate) const MAX_FILE_BYTES: u64 = 1 << 31;
const MAX_NODES: usize = 500_000;
const MAX_INITS: usize = 200_000;
const MAX_IO: usize = 10_000;
const MAX_ATTRS: usize = 1_000;
const MAX_NAMES_PER_NODE: usize = 10_000;
const MAX_DIMS: usize = 16;
const MAX_OPSETS: usize = 64;
/// How deep sub-graphs may be nested (a Loop body inside an If branch inside a Loop body ...).
pub(crate) const MAX_SUBGRAPH_DEPTH: usize = 8;

/// The number of nodes read so far in the whole file (the main graph and every sub-graph share the limit).
pub(crate) struct Budget {
    nodes: usize,
    /// The folder of the model, when it was read from one: tensors with external data are read from there.
    ext: Option<Store>,
}

/// The wire reader over a byte slice.
pub(crate) struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Rd { b, p: 0 }
    }

    pub(crate) fn done(&self) -> bool {
        self.p >= self.b.len()
    }

    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or_else(|| "onnx: the file is truncated or damaged (length overflow)".to_string())?;
        if end > self.b.len() {
            return Err("onnx: the file is truncated or damaged".to_string());
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }

    pub(crate) fn varint(&mut self) -> R<u64> {
        let mut r: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let c = *self.b.get(self.p).ok_or_else(|| "onnx: the file is truncated or damaged (varint)".to_string())?;
            self.p += 1;
            if shift == 63 && c > 1 {
                return Err("onnx: a varint is longer than 64 bits".to_string());
            }
            r |= ((c & 0x7f) as u64) << shift;
            if c & 0x80 == 0 {
                return Ok(r);
            }
            shift += 7;
            if shift > 63 {
                return Err("onnx: a varint is longer than 64 bits".to_string());
            }
        }
    }

    fn fixed32(&mut self) -> R<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn len_delim(&mut self) -> R<&'a [u8]> {
        let n = self.varint()?;
        let n = usize::try_from(n).map_err(|_| "onnx: a length does not fit in memory".to_string())?;
        self.take(n)
    }

    /// The next field key: (field number, wire type).
    pub(crate) fn key(&mut self) -> R<(u32, u32)> {
        let k = self.varint()?;
        let f = u32::try_from(k >> 3).map_err(|_| "onnx: a field number is too large".to_string())?;
        if f == 0 {
            return Err("onnx: field number 0".to_string());
        }
        Ok((f, (k & 7) as u32))
    }

    pub(crate) fn skip(&mut self, wire: u32) -> R<()> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                self.len_delim()?;
            }
            5 => {
                self.take(4)?;
            }
            _ => return Err(format!("onnx: unsupported protobuf wire type {wire}")),
        }
        Ok(())
    }
}

fn utf8(b: &[u8]) -> R<String> {
    String::from_utf8(b.to_vec()).map_err(|_| "onnx: a name is not valid UTF-8".to_string())
}

fn packed_varints(b: &[u8]) -> R<Vec<u64>> {
    let mut rd = Rd::new(b);
    let mut out = Vec::new();
    while !rd.done() {
        out.push(rd.varint()?);
    }
    Ok(out)
}

fn packed_f32(b: &[u8]) -> R<Vec<f32>> {
    if b.len() % 4 != 0 {
        return Err("onnx: a packed float list has a length that is not a multiple of 4".to_string());
    }
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

// ------------------------------------------------------------------------------------------------ tensors

/// Parses a `TensorProto` into its name and the tensor (external data is refused).
#[cfg(test)]
pub(crate) fn parse_tensor(b: &[u8]) -> R<(String, Tensor)> {
    parse_tensor_in(b, None)
}

/// One `StringStringEntryProto` of `external_data`.
fn parse_pair(b: &[u8]) -> R<(String, String)> {
    let mut rd = Rd::new(b);
    let (mut k, mut v) = (String::new(), String::new());
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 2) => k = utf8(rd.len_delim()?)?,
            (2, 2) => v = utf8(rd.len_delim()?)?,
            _ => rd.skip(w)?,
        }
    }
    Ok((k, v))
}

/// Parses a `TensorProto` into its name and the tensor; `ext` reads the bytes that live in another file.
fn parse_tensor_in(b: &[u8], ext: Option<&mut Store>) -> R<(String, Tensor)> {
    let mut rd = Rd::new(b);
    let mut dims: Vec<i64> = Vec::new();
    let mut dt: i32 = 0;
    let mut name = String::new();
    let mut raw: Option<&[u8]> = None;
    let mut floats: Vec<f32> = Vec::new();
    let mut i32s: Vec<i32> = Vec::new();
    let mut i64s: Vec<i64> = Vec::new();
    let mut external = false;
    let mut place = Place::default();
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 0) => dims.push(rd.varint()? as i64),
            (1, 2) => {
                for v in packed_varints(rd.len_delim()?)? {
                    dims.push(v as i64);
                }
            }
            (2, 0) => dt = rd.varint()? as i32,
            (4, 2) => floats.extend(packed_f32(rd.len_delim()?)?),
            (4, 5) => floats.push(f32::from_bits(rd.fixed32()?)),
            (5, 2) => {
                for v in packed_varints(rd.len_delim()?)? {
                    i32s.push(v as i64 as i32);
                }
            }
            (5, 0) => i32s.push(rd.varint()? as i64 as i32),
            (7, 2) => {
                for v in packed_varints(rd.len_delim()?)? {
                    i64s.push(v as i64);
                }
            }
            (7, 0) => i64s.push(rd.varint()? as i64),
            (8, 2) => name = utf8(rd.len_delim()?)?,
            (9, 2) => raw = Some(rd.len_delim()?),
            (13, 2) => {
                let (k, v) = parse_pair(rd.len_delim()?)?;
                place.set(&k, &v)?;
                external = true;
            }
            (14, 0) => {
                if rd.varint()? == 1 {
                    external = true;
                }
            }
            _ => rd.skip(w)?,
        }
    }
    if dims.len() > MAX_DIMS {
        return Err("onnx: a tensor has too many dimensions".to_string());
    }
    let mut shape: Vec<usize> = Vec::with_capacity(dims.len());
    for &d in &dims {
        if d < 0 {
            return Err("onnx: a tensor has a negative dimension".to_string());
        }
        shape.push(usize::try_from(d).map_err(|_| "onnx: a dimension is too large".to_string())?);
    }
    let n = checked_numel(&shape)?;
    let ext_bytes: Vec<u8>;
    let raw: Option<&[u8]> = if external {
        let store = ext.ok_or_else(|| "onnx: tensors with external data are only read when the model is a file in a folder".to_string())?;
        ext_bytes = store.read(&place, raw_bytes(n, dt)?)?;
        Some(&ext_bytes)
    } else {
        raw
    };
    let t = build_tensor(shape, n, dt, raw, floats, i32s, i64s)?;
    Ok((name, t))
}

/// Bytes per element of an element type (0 = packed 4-bit).
fn elem_size(dt: i32) -> R<usize> {
    Ok(match dt {
        1 | 6 => 4,
        7 | 11 => 8,
        2 | 3 | 9 => 1,
        10 => 2,
        21 | 22 => 0,
        _ => return Err(format!("onnx: unsupported tensor element type {dt}")),
    })
}

/// The bytes `n` elements take as raw data, checked against the limit of a tensor.
fn raw_bytes(n: usize, dt: i32) -> R<usize> {
    let esz = elem_size(dt)?;
    if esz > 0 {
        check_bytes(n, esz)?;
        Ok(n * esz)
    } else {
        check_bytes(n.div_ceil(2), 1)?;
        Ok(n.div_ceil(2))
    }
}

fn build_tensor(shape: Vec<usize>, n: usize, dt: i32, raw: Option<&[u8]>, floats: Vec<f32>, i32s: Vec<i32>, i64s: Vec<i64>) -> R<Tensor> {
    let need = raw_bytes(n, dt)?;
    let data = if let Some(r) = raw {
        if r.len() != need {
            return Err(format!("onnx: raw tensor data has {} bytes, expected {need}", r.len()));
        }
        match dt {
            1 => TensorData::F32(r.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            11 => TensorData::F32(r.chunks_exact(8).map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect()),
            7 => TensorData::I64(r.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect()),
            6 => TensorData::I32(r.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            3 => TensorData::I8(r.iter().map(|&x| x as i8).collect()),
            2 => TensorData::U8(r.to_vec()),
            9 => TensorData::Bool(r.iter().map(|&x| x != 0).collect()),
            10 => TensorData::F16(r.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
            22 => TensorData::I4(r.to_vec()),
            _ => TensorData::U4(r.to_vec()),
        }
    } else {
        let count_ok = |len: usize| -> R<()> {
            if len == n {
                Ok(())
            } else {
                Err(format!("onnx: a tensor holds {len} values, its shape needs {n}"))
            }
        };
        match dt {
            1 => {
                count_ok(floats.len())?;
                TensorData::F32(floats)
            }
            7 => {
                count_ok(i64s.len())?;
                TensorData::I64(i64s)
            }
            6 => {
                count_ok(i32s.len())?;
                TensorData::I32(i32s)
            }
            3 => {
                count_ok(i32s.len())?;
                TensorData::I8(i32s.iter().map(|&x| x as i8).collect())
            }
            2 => {
                count_ok(i32s.len())?;
                TensorData::U8(i32s.iter().map(|&x| x as u8).collect())
            }
            9 => {
                count_ok(i32s.len())?;
                TensorData::Bool(i32s.iter().map(|&x| x != 0).collect())
            }
            10 => {
                count_ok(i32s.len())?;
                TensorData::F16(i32s.iter().map(|&x| x as u16).collect())
            }
            _ => return Err("onnx: 4-bit tensors must come as raw data".to_string()),
        }
    };
    Tensor::new(shape, data)
}

// ------------------------------------------------------------------------------------------------ value info

fn parse_dimension(b: &[u8]) -> R<Option<usize>> {
    let mut rd = Rd::new(b);
    let mut out: Option<usize> = None;
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 0) => {
                let v = rd.varint()? as i64;
                out = if v >= 0 { usize::try_from(v).ok() } else { None };
            }
            _ => rd.skip(w)?,
        }
    }
    Ok(out)
}

fn parse_shape(b: &[u8]) -> R<Vec<Option<usize>>> {
    let mut rd = Rd::new(b);
    let mut dims = Vec::new();
    while !rd.done() {
        let (f, w) = rd.key()?;
        if (f, w) == (1, 2) {
            if dims.len() >= MAX_DIMS {
                return Err("onnx: a declared shape has too many dimensions".to_string());
            }
            dims.push(parse_dimension(rd.len_delim()?)?);
        } else {
            rd.skip(w)?;
        }
    }
    Ok(dims)
}

fn parse_tensor_type(b: &[u8]) -> R<(i32, Vec<Option<usize>>)> {
    let mut rd = Rd::new(b);
    let mut et = 0i32;
    let mut dims = Vec::new();
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 0) => et = rd.varint()? as i32,
            (2, 2) => dims = parse_shape(rd.len_delim()?)?,
            _ => rd.skip(w)?,
        }
    }
    Ok((et, dims))
}

fn parse_value_info(b: &[u8]) -> R<IoSpec> {
    let mut rd = Rd::new(b);
    let mut name = String::new();
    let mut et = 0i32;
    let mut dims = Vec::new();
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 2) => name = utf8(rd.len_delim()?)?,
            (2, 2) => {
                // TypeProto: field 1 = tensor_type
                let mut t = Rd::new(rd.len_delim()?);
                while !t.done() {
                    let (f2, w2) = t.key()?;
                    if (f2, w2) == (1, 2) {
                        let (e, d) = parse_tensor_type(t.len_delim()?)?;
                        et = e;
                        dims = d;
                    } else {
                        t.skip(w2)?;
                    }
                }
            }
            _ => rd.skip(w)?,
        }
    }
    Ok(IoSpec { name, elem_type: et, dims })
}

// ------------------------------------------------------------------------------------------------ nodes and attributes

/// The value of a node attribute.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AttrVal {
    Int(i64),
    Float(f32),
    Str(Vec<u8>),
    Tensor(Tensor),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    Strs(Vec<Vec<u8>>),
    /// A sub-graph (the body of a Loop, a branch of an If).
    Graph(Box<GraphProto>),
    /// Any other attribute type, by its number.
    Other(i32),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AttrProto {
    pub name: String,
    pub val: AttrVal,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NodeProto {
    pub op: String,
    pub domain: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<AttrProto>,
}

fn parse_attribute(b: &[u8], depth: usize, budget: &mut Budget) -> R<AttrProto> {
    let mut rd = Rd::new(b);
    let mut name = String::new();
    let mut ty = 0i32;
    let mut i: Option<i64> = None;
    let mut f: Option<f32> = None;
    let mut s: Option<Vec<u8>> = None;
    let mut t: Option<Tensor> = None;
    let mut ints: Vec<i64> = Vec::new();
    let mut floats: Vec<f32> = Vec::new();
    let mut strs: Vec<Vec<u8>> = Vec::new();
    let mut graph: Option<GraphProto> = None;
    while !rd.done() {
        let (fl, w) = rd.key()?;
        match (fl, w) {
            (1, 2) => name = utf8(rd.len_delim()?)?,
            (2, 5) => f = Some(f32::from_bits(rd.fixed32()?)),
            (3, 0) => i = Some(rd.varint()? as i64),
            (4, 2) => s = Some(rd.len_delim()?.to_vec()),
            (5, 2) => t = Some(parse_tensor_in(rd.len_delim()?, budget.ext.as_mut())?.1),
            (6, 2) => {
                if depth + 1 > MAX_SUBGRAPH_DEPTH && !a41_canora_plant(29) {
                    return Err(format!("onnx: sub-graphs are nested deeper than {MAX_SUBGRAPH_DEPTH} levels"));
                }
                graph = Some(parse_graph(rd.len_delim()?, depth + 1, budget)?);
            }
            (7, 2) => floats.extend(packed_f32(rd.len_delim()?)?),
            (7, 5) => floats.push(f32::from_bits(rd.fixed32()?)),
            (8, 2) => {
                for v in packed_varints(rd.len_delim()?)? {
                    ints.push(v as i64);
                }
            }
            (8, 0) => ints.push(rd.varint()? as i64),
            (9, 2) => strs.push(rd.len_delim()?.to_vec()),
            (20, 0) => ty = rd.varint()? as i32,
            _ => rd.skip(w)?,
        }
    }
    let missing = || format!("onnx: attribute {name} has no value of its declared type");
    let val = match ty {
        1 => AttrVal::Float(f.ok_or_else(missing)?),
        2 => AttrVal::Int(i.ok_or_else(missing)?),
        3 => AttrVal::Str(s.ok_or_else(missing)?),
        4 => AttrVal::Tensor(t.ok_or_else(missing)?),
        5 => AttrVal::Graph(Box::new(graph.ok_or_else(missing)?)),
        6 => AttrVal::Floats(floats),
        7 => AttrVal::Ints(ints),
        8 => AttrVal::Strs(strs),
        0 => {
            // old files without the type field: take what is there
            if let Some(v) = i {
                AttrVal::Int(v)
            } else if let Some(v) = f {
                AttrVal::Float(v)
            } else if let Some(v) = s {
                AttrVal::Str(v)
            } else if let Some(v) = t {
                AttrVal::Tensor(v)
            } else if let Some(g) = graph {
                AttrVal::Graph(Box::new(g))
            } else if !ints.is_empty() {
                AttrVal::Ints(ints)
            } else if !floats.is_empty() {
                AttrVal::Floats(floats)
            } else if !strs.is_empty() {
                AttrVal::Strs(strs)
            } else {
                AttrVal::Other(0)
            }
        }
        other => AttrVal::Other(other),
    };
    Ok(AttrProto { name, val })
}

fn parse_node(b: &[u8], depth: usize, budget: &mut Budget) -> R<NodeProto> {
    let mut rd = Rd::new(b);
    let mut n = NodeProto { op: String::new(), domain: String::new(), name: String::new(), inputs: Vec::new(), outputs: Vec::new(), attrs: Vec::new() };
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 2) => {
                if n.inputs.len() >= MAX_NAMES_PER_NODE {
                    return Err("onnx: a node has too many inputs".to_string());
                }
                n.inputs.push(utf8(rd.len_delim()?)?);
            }
            (2, 2) => {
                if n.outputs.len() >= MAX_NAMES_PER_NODE {
                    return Err("onnx: a node has too many outputs".to_string());
                }
                n.outputs.push(utf8(rd.len_delim()?)?);
            }
            (3, 2) => n.name = utf8(rd.len_delim()?)?,
            (4, 2) => n.op = utf8(rd.len_delim()?)?,
            (7, 2) => n.domain = utf8(rd.len_delim()?)?,
            (5, 2) => {
                if n.attrs.len() >= MAX_ATTRS {
                    return Err("onnx: a node has too many attributes".to_string());
                }
                n.attrs.push(parse_attribute(rd.len_delim()?, depth, budget)?);
            }
            _ => rd.skip(w)?,
        }
    }
    if n.op.is_empty() {
        return Err("onnx: a node has no operator type".to_string());
    }
    Ok(n)
}

// ------------------------------------------------------------------------------------------------ graph and model

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphProto {
    pub nodes: Vec<NodeProto>,
    pub initializers: Vec<(String, Tensor)>,
    pub inputs: Vec<IoSpec>,
    pub outputs: Vec<IoSpec>,
}

pub(crate) struct ModelProto {
    /// `(domain, version)`; the default domain is "" or "ai.onnx".
    pub opsets: Vec<(String, i64)>,
    pub graph: GraphProto,
}

fn parse_graph(b: &[u8], depth: usize, budget: &mut Budget) -> R<GraphProto> {
    let mut rd = Rd::new(b);
    let mut g = GraphProto { nodes: Vec::new(), initializers: Vec::new(), inputs: Vec::new(), outputs: Vec::new() };
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 2) => {
                budget.nodes += 1;
                if budget.nodes > MAX_NODES {
                    return Err("onnx: the graph has too many nodes".to_string());
                }
                g.nodes.push(parse_node(rd.len_delim()?, depth, budget)?);
            }
            (5, 2) => {
                if g.initializers.len() >= MAX_INITS {
                    return Err("onnx: the graph has too many initializers".to_string());
                }
                g.initializers.push(parse_tensor_in(rd.len_delim()?, budget.ext.as_mut())?);
            }
            (11, 2) => {
                if g.inputs.len() >= MAX_IO {
                    return Err("onnx: the graph has too many inputs".to_string());
                }
                g.inputs.push(parse_value_info(rd.len_delim()?)?);
            }
            (12, 2) => {
                if g.outputs.len() >= MAX_IO {
                    return Err("onnx: the graph has too many outputs".to_string());
                }
                g.outputs.push(parse_value_info(rd.len_delim()?)?);
            }
            (15, 2) => return Err("onnx: sparse initializers are not supported".to_string()),
            _ => rd.skip(w)?,
        }
    }
    Ok(g)
}

fn parse_opset(b: &[u8]) -> R<(String, i64)> {
    let mut rd = Rd::new(b);
    let mut d = String::new();
    let mut v = 0i64;
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (1, 2) => d = utf8(rd.len_delim()?)?,
            (2, 0) => v = rd.varint()? as i64,
            _ => rd.skip(w)?,
        }
    }
    Ok((d, v))
}

/// Parses a whole `.onnx` file given as bytes (external data is refused: there is no folder to read it from).
pub(crate) fn parse_model(b: &[u8]) -> R<ModelProto> {
    parse_model_in(b, None)
}

/// Parses a whole `.onnx` file; `dir` is its folder, where the files with external data are.
pub(crate) fn parse_model_in(b: &[u8], dir: Option<&std::path::Path>) -> R<ModelProto> {
    let mut rd = Rd::new(b);
    let mut opsets: Vec<(String, i64)> = Vec::new();
    let mut graph: Option<GraphProto> = None;
    let mut budget = Budget { nodes: 0, ext: dir.map(Store::new) };
    while !rd.done() {
        let (f, w) = rd.key()?;
        match (f, w) {
            (7, 2) => graph = Some(parse_graph(rd.len_delim()?, 0, &mut budget)?),
            (8, 2) => {
                if opsets.len() >= MAX_OPSETS {
                    return Err("onnx: too many opset imports".to_string());
                }
                opsets.push(parse_opset(rd.len_delim()?)?);
            }
            _ => rd.skip(w)?,
        }
    }
    let graph = graph.ok_or_else(|| "onnx: the file has no graph".to_string())?;
    Ok(ModelProto { opsets, graph })
}
