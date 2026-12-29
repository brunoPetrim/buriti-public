//! The public face of the interpreter: load a file, look at its inputs and outputs, run it (fork T1a).

use std::path::Path;
use std::sync::atomic::AtomicBool;

use super::exec::run_graph;
use super::graph::Graph;
use super::proto::{parse_model, parse_model_in, GraphProto, MAX_FILE_BYTES};
use super::tensor::R;
use super::types::{IoSpec, Tensor};

/// A loaded ONNX model. Loading checks every operator, so a model that loads can run (apart from errors that depend on the data).
pub struct Session {
    graph: Graph,
}

impl Session {
    /// Reads the file as DATA (nothing in it is executed) and builds the graph.
    pub fn load(path: &Path) -> R<Session> {
        let meta = std::fs::metadata(path).map_err(|e| format!("onnx: cannot read {}: {e}", path.display()))?;
        if meta.len() > MAX_FILE_BYTES {
            return Err("onnx: the file is larger than 2 GiB".to_string());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("onnx: cannot read {}: {e}", path.display()))?;
        // the folder of the file: tensors with external data are read from it (a70)
        let model = parse_model_in(&bytes, path.parent())?;
        drop(bytes);
        Ok(Session { graph: Graph::from_model(model)? })
    }

    /// Like `load`, with a correction of the graph before it is checked (a71: the published Kokoro export left a part of the model out). The file
    /// itself is not changed.
    pub(crate) fn load_edited(path: &Path, edit: &dyn Fn(&mut GraphProto) -> R<()>) -> R<Session> {
        let meta = std::fs::metadata(path).map_err(|e| format!("onnx: cannot read {}: {e}", path.display()))?;
        if meta.len() > MAX_FILE_BYTES {
            return Err("onnx: the file is larger than 2 GiB".to_string());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("onnx: cannot read {}: {e}", path.display()))?;
        let mut model = parse_model_in(&bytes, path.parent())?;
        drop(bytes);
        edit(&mut model.graph)?;
        Ok(Session { graph: Graph::from_model(model)? })
    }

    /// Builds a session from the bytes of a file.
    pub fn from_bytes(bytes: &[u8]) -> R<Session> {
        let model = parse_model(bytes)?;
        Ok(Session { graph: Graph::from_model(model)? })
    }

    /// Keeps every float16 value of the graph in float32 between the operators instead of rounding it back: the weights stay the ones of the file,
    /// the activations take twice the memory. For a graph exported to float16 whose running sums leave the range of the format: the sine source of
    /// Canora multiplies the running phase by 300, which passes 65504 after a few seconds of speech (infinity, then sin = NaN) and has already lost
    /// whole turns of the phase long before that. An output declared float16 is returned as float32.
    pub(crate) fn compute_in_f32(mut self) -> Session {
        self.graph.wide = !super::a41_canora_plant(36);
        self
    }

    /// The inputs the caller must give (the initializers are not listed).
    pub fn inputs(&self) -> &[IoSpec] {
        &self.graph.inputs
    }

    pub fn outputs(&self) -> &[IoSpec] {
        &self.graph.outputs
    }

    /// Runs the graph. `seed` drives the random noise (the same seed gives the same bytes); the `cancel` flag is checked between nodes.
    pub fn run(&self, inputs: &[(&str, Tensor)], seed: u64, cancel: &AtomicBool) -> R<Vec<(String, Tensor)>> {
        let (outs, _) = self.run_with_trace(inputs, seed, cancel, &[])?;
        Ok(outs)
    }

    /// Like `run`, and also returns the values of the named intermediate tensors (they are kept alive until the end), so that a later
    /// port can be compared node by node.
    pub fn run_with_trace(&self, inputs: &[(&str, Tensor)], seed: u64, cancel: &AtomicBool, keep: &[&str]) -> R<(Vec<(String, Tensor)>, Vec<(String, Tensor)>)> {
        self.check_inputs(inputs)?;
        run_graph(&self.graph, inputs, seed, cancel, keep)
    }

    /// Tests only: how many float16 initializers were widened to float32 so far.
    #[cfg(test)]
    pub(crate) fn f32_cache_conversions(&self) -> usize {
        self.graph.f32_cache.conversions()
    }

    /// Tests only: how many widened initializers the cache holds.
    #[cfg(test)]
    pub(crate) fn f32_cache_len(&self) -> usize {
        self.graph.f32_cache.len()
    }

    /// A named weight of the file (an initializer), as stored.
    pub(crate) fn initializer(&self, name: &str) -> Option<&Tensor> {
        self.graph.inits.get(name)
    }

    fn check_inputs(&self, inputs: &[(&str, Tensor)]) -> R<()> {
        for spec in &self.graph.inputs {
            let (_, t) = inputs.iter().find(|(n, _)| *n == spec.name).ok_or_else(|| format!("onnx: the input {} is missing", spec.name))?;
            if spec.elem_type != 0 && t.elem_type() != spec.elem_type {
                return Err(format!("onnx: the input {} must have element type {}, got {} ({})", spec.name, spec.elem_type, t.elem_type(), t.type_name()));
            }
            if !spec.dims.is_empty() {
                if t.shape.len() != spec.dims.len() {
                    return Err(format!("onnx: the input {} must have {} dimensions, got shape {:?}", spec.name, spec.dims.len(), t.shape));
                }
                for (d, s) in spec.dims.iter().zip(t.shape.iter()) {
                    if let Some(want) = d {
                        if want != s {
                            return Err(format!("onnx: the input {} has shape {:?}, the model declares {:?}", spec.name, t.shape, spec.dims));
                        }
                    }
                }
            }
        }
        for (n, _) in inputs {
            if !self.graph.inputs.iter().any(|s| s.name == *n) {
                return Err(format!("onnx: the model has no input named {n}"));
            }
        }
        Ok(())
    }
}
