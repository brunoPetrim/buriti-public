//! The weights of a Cohere Transcribe folder: matrices left in the mapped safetensors file (bf16, multiplied as f32) or, on
//! request, 8-bit copies made at load time (Q8_0, the kernels of the chat models), and the small vectors as f32.

use std::sync::Arc;

use rayon::prelude::*;

use super::{bad_file, plant};
use crate::{
    hfmodel::safetensors::{StDir, StDtype, StTensor},
    native::{
        gguf::Dtype,
        model::{matmat_mm, Tensor},
        quant::{dequant_row, dot_row},
        vision::gemm,
    },
    quantize::kernels::{quantize_row, row_size},
};

/// Vectors multiplied at once by the 8-bit kernels.
const CHUNK: usize = 32;

/// The folder and the choice of precision.
pub struct Store {
    dir: Arc<StDir>,
    int8: bool,
}

/// `rows x cols` weights with an optional bias: `y = W x + b`.
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    dir: Arc<StDir>,
    at: StTensor,
    dtype: Dtype,
    bias: Option<Vec<f32>>,
    q8: Option<(Vec<u8>, Tensor)>,
}

impl Store {
    pub fn new(dir: StDir, int8: bool) -> Store {
        Store { dir: Arc::new(dir), int8 }
    }

    fn find(&self, name: &str) -> Result<(StTensor, Dtype), String> {
        let t = self.dir.get(name).ok_or_else(|| bad_file(&format!("missing tensor {name}")))?;
        let dtype = match t.dtype {
            StDtype::F32 => Dtype::F32,
            StDtype::F16 => Dtype::F16,
            StDtype::BF16 => Dtype::BF16,
            _ => return Err(bad_file(&format!("tensor {name} is not made of floats"))),
        };
        Ok((t.clone(), dtype))
    }

    /// A vector (or a small table) of `n` values as f32.
    pub fn vec(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let (t, dtype) = self.find(name)?;
        let have: usize = t.shape.iter().product();
        if have != n {
            return Err(bad_file(&format!("tensor {name} has {have} values, {n} expected")));
        }
        let mut out = vec![0f32; n];
        dequant_row(dtype, self.dir.bytes(&t), &mut out);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(bad_file(&format!("tensor {name} has values that are not finite")));
        }
        Ok(out)
    }

    /// `{base}.weight` (every dimension after the first counts as a column) and, when asked, `{base}.bias`. `big`: one of the
    /// matrices worth an 8-bit copy when the store makes them.
    pub fn mat(&self, base: &str, rows: usize, cols: usize, bias: bool, big: bool) -> Result<Mat, String> {
        let name = format!("{base}.weight");
        let (at, dtype) = self.find(&name)?;
        if at.shape.first() != Some(&rows) || at.shape[1..].iter().product::<usize>() != cols {
            return Err(bad_file(&format!("tensor {name} has the shape {:?}, {rows} x {cols} expected", at.shape)));
        }
        let bias = if bias { Some(self.vec(&format!("{base}.bias"), rows)?) } else { None };
        let mut m = Mat { rows, cols, dir: self.dir.clone(), at, dtype, bias, q8: None };
        if self.int8 && big && cols % 32 == 0 {
            let rb = row_size(Dtype::Q8_0, cols);
            let mut bytes = vec![0u8; rows * rb];
            bytes.par_chunks_mut(rb).enumerate().for_each_init(
                || vec![0f32; cols],
                |tmp, (r, out)| {
                    m.row(r, tmp);
                    quantize_row(Dtype::Q8_0, tmp, out);
                },
            );
            m.q8 = Some((bytes, Tensor::plain(Dtype::Q8_0, rows, cols, 0)));
        }
        Ok(m)
    }
}

impl Mat {
    /// Row `r` of the file as f32 (the embedding of a token).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let bytes = self.dir.bytes(&self.at);
        let rb = bytes.len() / self.rows;
        dequant_row(self.dtype, &bytes[r * rb..(r + 1) * rb], out);
    }

    /// Many vectors at once (the encoder): the tiled f32 product, or the 8-bit kernels.
    pub fn wide(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * self.rows];
        match &self.q8 {
            Some(q) => self.int8(q, x, n, &mut out),
            None => gemm::linear_bytes(self.dir.bytes(&self.at), self.dtype, self.rows, self.cols, x, n, self.bias.as_deref(), &mut out),
        }
        out
    }

    /// One vector (a step of the decoder): one dot product per row, the rows shared among the threads.
    pub fn one(&self, x: &[f32], out: &mut [f32]) {
        assert!(x.len() == self.cols && out.len() == self.rows);
        if let Some(q) = &self.q8 {
            return self.int8(q, x, 1, out);
        }
        let bytes = self.dir.bytes(&self.at);
        let rb = bytes.len() / self.rows;
        // tasks of about 64 thousand products: waking a thread costs more than a smaller one
        let per_task = ((1 << 16) / self.cols.max(1)).max(1);
        out.par_chunks_mut(per_task).enumerate().for_each(|(c, o)| {
            for (i, v) in o.iter_mut().enumerate() {
                let r = c * per_task + i;
                *v = dot_row(self.dtype, &bytes[r * rb..(r + 1) * rb], x) + self.bias.as_ref().map_or(0.0, |b| b[r]);
            }
        });
    }

    fn int8(&self, (bytes, tensor): &(Vec<u8>, Tensor), x: &[f32], n: usize, out: &mut [f32]) {
        for (xc, oc) in x.chunks(CHUNK * self.cols).zip(out.chunks_mut(CHUNK * self.rows)) {
            matmat_mm(bytes, tensor, xc, xc.len() / self.cols, self.rows, oc);
        }
        debug_assert_eq!(x.len(), n * self.cols);
        if let Some(b) = self.bias.as_ref().filter(|_| !plant(19)) {
            out.par_chunks_mut(self.rows).for_each(|row| row.iter_mut().zip(b).for_each(|(o, b)| *o += b));
        }
    }
}
