//! The network behind the tools. The pipelines call the `Net` trait only; the real implementation runs an ONNX file through the project's own
//! interpreter (`crate::onnx`), the tests inject a closure.
//!
//! WHAT WAS NOT PROVEN: no real file was loaded. The names are read from the file at load time (`Session::inputs` and `outputs`): the single input,
//! and the FIRST output (for U2-Netp the fused map `d0`, the first of seven). Whether the real files use operators the interpreter knows
//! (Conv 2-D, MaxPool, Resize, DepthToSpace, PRelu...) depends on the sibling work that adds them; a missing operator is an error at load time.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use crate::onnx::{Session, Tensor, TensorData};

/// One tensor in, one tensor out, NCHW float32.
pub trait Net: Send + Sync {
    /// `input` has `shape[0] * shape[1] * shape[2] * shape[3]` values. Returns the output values and its shape. Looks at `cancel`.
    fn infer(&self, input: Vec<f32>, shape: [usize; 4], cancel: &AtomicBool) -> Result<(Vec<f32>, Vec<usize>), String>;

    /// Like `infer` for a network with several outputs: the values and the shape of each name in `names` (a70, BEN3).
    fn infer_named(&self, _input: Vec<f32>, _shape: [usize; 4], names: &[&str], _cancel: &AtomicBool) -> Result<Vec<(Vec<f32>, Vec<usize>)>, String> {
        Err(format!("this network does not give the outputs {names:?}"))
    }

    /// A network that takes one height and width only (`Some((w, h))`); `None` = any size.
    fn fixed_size(&self) -> Option<(usize, usize)> {
        None
    }
}

/// Loads a model file as a `Net`. The tests inject their own.
pub trait NetLoader: Send + Sync {
    fn load(&self, file: &Path) -> Result<Box<dyn Net>, String>;
}

/// The real loader: the ONNX interpreter.
pub struct OnnxLoader;

impl NetLoader for OnnxLoader {
    fn load(&self, file: &Path) -> Result<Box<dyn Net>, String> {
        Ok(Box::new(OnnxNet::load(file)?))
    }
}

pub struct OnnxNet {
    session: Session,
    input: String,
    output: String,
    fixed: Option<(usize, usize)>,
}

impl OnnxNet {
    pub fn load(file: &Path) -> Result<OnnxNet, String> {
        let session = Session::load(file)?;
        let ins = session.inputs();
        if ins.len() != 1 {
            return Err(format!("the model has {} inputs, expected 1", ins.len()));
        }
        let input = ins[0].name.clone();
        // NCHW with a dynamic height and width is the usual export; a fixed one is honoured (the tile gets that size)
        let fixed = match ins[0].dims.as_slice() {
            [_, _, Some(h), Some(w)] => Some((*w, *h)),
            _ => None,
        };
        let output = session.outputs().first().ok_or("the model has no output")?.name.clone();
        Ok(OnnxNet { session, input, output, fixed })
    }
}

impl Net for OnnxNet {
    fn infer(&self, input: Vec<f32>, shape: [usize; 4], cancel: &AtomicBool) -> Result<(Vec<f32>, Vec<usize>), String> {
        let t = Tensor { shape: shape.to_vec(), data: TensorData::F32(input) };
        let outs = self.session.run(&[(self.input.as_str(), t)], 0, cancel)?;
        let (_, o) = outs.into_iter().find(|(n, _)| *n == self.output).ok_or("the model did not return its output")?;
        match o.data {
            TensorData::F32(v) => Ok((v, o.shape)),
            _ => Err("the model output is not float32".to_string()),
        }
    }

    fn infer_named(&self, input: Vec<f32>, shape: [usize; 4], names: &[&str], cancel: &AtomicBool) -> Result<Vec<(Vec<f32>, Vec<usize>)>, String> {
        let t = Tensor { shape: shape.to_vec(), data: TensorData::F32(input) };
        let mut outs = self.session.run(&[(self.input.as_str(), t)], 0, cancel)?;
        let mut found = Vec::with_capacity(names.len());
        for name in names {
            let at = outs.iter().position(|(n, _)| n == name).ok_or_else(|| format!("the model has no output named {name}"))?;
            let (_, o) = outs.swap_remove(at);
            match o.data {
                TensorData::F32(v) => found.push((v, o.shape)),
                _ => return Err(format!("the model output {name} is not float32")),
            }
        }
        Ok(found)
    }

    fn fixed_size(&self) -> Option<(usize, usize)> {
        self.fixed
    }
}
