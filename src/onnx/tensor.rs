//! Helpers on the tensor types of the ONNX interpreter: checked sizes, constructors, typed accessors (fork T1a).

use super::types::{Tensor, TensorData};

/// `Result` with an English message, as everywhere in the interpreter.
pub(crate) type R<T> = Result<T, String>;

/// The largest tensor the interpreter builds or accepts, in bytes (1 GiB).
pub(crate) const MAX_TENSOR_BYTES: usize = 1 << 30;

/// Product of a shape with overflow checking.
pub(crate) fn checked_numel(shape: &[usize]) -> R<usize> {
    let mut n: usize = 1;
    for &d in shape {
        n = n.checked_mul(d).ok_or_else(|| "onnx: a tensor shape is too large".to_string())?;
    }
    Ok(n)
}

/// Refuses a tensor of `numel` elements of `bytes_per_elem` bytes when it would pass the 1 GiB limit.
pub(crate) fn check_bytes(numel: usize, bytes_per_elem: usize) -> R<()> {
    match numel.checked_mul(bytes_per_elem) {
        Some(b) if b <= MAX_TENSOR_BYTES => Ok(()),
        _ => Err("onnx: a tensor would pass the limit of 1 GiB".to_string()),
    }
}

/// Row-major strides of a shape, in elements (signed, because slices may walk backwards).
pub(crate) fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut st = vec![0isize; shape.len()];
    let mut acc: isize = 1;
    for i in (0..shape.len()).rev() {
        st[i] = acc;
        acc = acc.saturating_mul(shape[i].max(1) as isize);
    }
    st
}

/// Bytes per element of the types the interpreter stores unpacked (the 4-bit types are packed and have no size here).
pub(crate) fn elem_bytes(d: &TensorData) -> usize {
    match d {
        TensorData::F32(_) | TensorData::I32(_) => 4,
        TensorData::I64(_) => 8,
        TensorData::I8(_) | TensorData::U8(_) | TensorData::Bool(_) => 1,
        TensorData::F16(_) => 2,
        TensorData::I4(_) | TensorData::U4(_) => 1,
    }
}

impl Tensor {
    /// A tensor checked against its data length and the 1 GiB limit.
    pub(crate) fn new(shape: Vec<usize>, data: TensorData) -> R<Tensor> {
        let n = checked_numel(&shape)?;
        let (len, packed) = match &data {
            TensorData::F32(v) => (v.len(), false),
            TensorData::I64(v) => (v.len(), false),
            TensorData::I32(v) => (v.len(), false),
            TensorData::I8(v) => (v.len(), false),
            TensorData::U8(v) => (v.len(), false),
            TensorData::Bool(v) => (v.len(), false),
            TensorData::F16(v) => (v.len(), false),
            TensorData::I4(v) => (v.len(), true),
            TensorData::U4(v) => (v.len(), true),
        };
        let want = if packed { n.div_ceil(2) } else { n };
        if len != want {
            return Err(format!("onnx: a tensor of shape {shape:?} needs {want} stored values, got {len}"));
        }
        check_bytes(n, elem_bytes(&data))?;
        Ok(Tensor { shape, data })
    }

    pub(crate) fn of_f32(shape: Vec<usize>, v: Vec<f32>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len());
        Tensor { shape, data: TensorData::F32(v) }
    }

    pub(crate) fn of_i64(shape: Vec<usize>, v: Vec<i64>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len());
        Tensor { shape, data: TensorData::I64(v) }
    }

    pub(crate) fn of_i32(shape: Vec<usize>, v: Vec<i32>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len());
        Tensor { shape, data: TensorData::I32(v) }
    }

    pub(crate) fn of_bool(shape: Vec<usize>, v: Vec<bool>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len());
        Tensor { shape, data: TensorData::Bool(v) }
    }

    /// A 1-D `int64` tensor.
    pub(crate) fn vec_i64(v: Vec<i64>) -> Tensor {
        Tensor { shape: vec![v.len()], data: TensorData::I64(v) }
    }

    /// Number of elements (the shape was checked when the tensor was built).
    pub(crate) fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The ONNX `TensorProto.DataType` number of the element type.
    pub(crate) fn elem_type(&self) -> i32 {
        match &self.data {
            TensorData::F32(_) => 1,
            TensorData::U8(_) => 2,
            TensorData::I8(_) => 3,
            TensorData::I32(_) => 6,
            TensorData::I64(_) => 7,
            TensorData::Bool(_) => 9,
            TensorData::F16(_) => 10,
            TensorData::U4(_) => 21,
            TensorData::I4(_) => 22,
        }
    }

    pub(crate) fn type_name(&self) -> &'static str {
        match &self.data {
            TensorData::F32(_) => "float32",
            TensorData::U8(_) => "uint8",
            TensorData::I8(_) => "int8",
            TensorData::I32(_) => "int32",
            TensorData::I64(_) => "int64",
            TensorData::Bool(_) => "bool",
            TensorData::F16(_) => "float16",
            TensorData::U4(_) => "uint4",
            TensorData::I4(_) => "int4",
        }
    }

    pub(crate) fn f32s(&self) -> R<&[f32]> {
        match &self.data {
            TensorData::F32(v) => Ok(v),
            _ => Err(format!("onnx: expected a float32 tensor, got {}", self.type_name())),
        }
    }

    pub(crate) fn i64s(&self) -> R<&[i64]> {
        match &self.data {
            TensorData::I64(v) => Ok(v),
            _ => Err(format!("onnx: expected an int64 tensor, got {}", self.type_name())),
        }
    }

    pub(crate) fn bools(&self) -> R<&[bool]> {
        match &self.data {
            TensorData::Bool(v) => Ok(v),
            _ => Err(format!("onnx: expected a bool tensor, got {}", self.type_name())),
        }
    }

    /// An `int64` or `int32` tensor as a list of `i64` (shapes, axes, indices).
    pub(crate) fn ints(&self) -> R<Vec<i64>> {
        match &self.data {
            TensorData::I64(v) => Ok(v.clone()),
            TensorData::I32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
            _ => Err(format!("onnx: expected an int64 or int32 tensor, got {}", self.type_name())),
        }
    }

    /// A one-element float tensor as a number.
    pub(crate) fn scalar_f32(&self) -> R<f32> {
        match &self.data {
            TensorData::F32(v) if v.len() == 1 => Ok(v[0]),
            _ => Err(format!("onnx: expected a one-element float32 tensor, got {} with shape {:?}", self.type_name(), self.shape)),
        }
    }

    /// A one-element integer tensor as a number.
    pub(crate) fn scalar_i64(&self) -> R<i64> {
        let v = self.ints()?;
        if v.len() == 1 {
            Ok(v[0])
        } else {
            Err(format!("onnx: expected a one-element integer tensor, got shape {:?}", self.shape))
        }
    }
}
