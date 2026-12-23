//! Contract of the small pure-Rust ONNX interpreter (lead, 2026-12-22).
//!
//! Scope: run the Kitten TTS 2 graphs and the Canora (Kokoro-style) float16 graph: weight-only DequantizeLinear, float activations
//! (float16 is computed by promotion to float32), sub-graphs of Loop and If, sequences inside the graph, no custom domains, one eager pass. Additive changes allowed; tell the others in your report.
//! Public API every user of the crate relies on:
//!   `Session::load(path: &Path) -> Result<Session, String>`      (reads the whole .onnx file as DATA; nothing is executed)
//!   `Session::inputs(&self) -> &[IoSpec]`, `Session::outputs(&self) -> &[IoSpec]`
//!   `Session::run(&self, inputs: &[(&str, Tensor)], seed: u64, cancel: &AtomicBool) -> Result<Vec<(String, Tensor)>, String>`
//! `seed` drives RandomNormalLike (the only unseeded op of the Kitten graphs): the same seed gives the same bytes.

/// Element data of a tensor, row-major.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
    /// IEEE half precision, raw bits (T1a, additive): the int4 graphs keep their scales and their dequantized weights in it.
    F16(Vec<u16>),
    /// Packed signed 4-bit integers, two per byte, the first element in the LOW nibble; the length is `ceil(numel / 2)` bytes (T1a, additive).
    I4(Vec<u8>),
    /// Packed unsigned 4-bit integers, same packing (T1a, additive).
    U4(Vec<u8>),
}

/// A dense tensor: `shape` in elements, row-major, `data.len() == shape.iter().product()` (a scalar has an empty shape).
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

/// One graph input or output as declared in the file (`None` in `dims` = a dynamic dimension).
#[derive(Clone, Debug, PartialEq)]
pub struct IoSpec {
    pub name: String,
    /// ONNX TensorProto.DataType number (1 = float, 7 = int64, 6 = int32, 3 = int8, 2 = uint8, 9 = bool, 10 = float16).
    pub elem_type: i32,
    pub dims: Vec<Option<usize>>,
}
