//! The two networks behind small traits, so that the tests can put a fake in their place.

use std::{path::Path, sync::atomic::AtomicBool};

use crate::onnx::{Session, Tensor};

use super::segment::WINDOW;

/// Mel bands of the features.
pub(crate) const MELS: usize = 80;

pub(crate) trait SegNet: Sync {
    /// The class scores of one window of `WINDOW` samples (-1 to 1): `FRAMES` rows of `CLASSES`.
    fn scores(&self, window: Vec<f32>, cancel: &AtomicBool) -> Result<Vec<f32>, String>;
}

pub(crate) trait EmbNet: Sync {
    /// The features of the trunk for `frames` rows of `MELS` features: (rows, columns, values), one row per feature, one column per 8 input frames.
    fn trunk(&self, feats: Vec<f32>, frames: usize, cancel: &AtomicBool) -> Result<(usize, usize, Vec<f32>), String>;
    /// The speaker vector of the pooled statistics (the means, then the deviations).
    fn project(&self, stats: &[f32]) -> Result<Vec<f32>, String>;
}

pub(crate) struct OnnxSeg(Session);

impl OnnxSeg {
    pub fn load(path: &Path) -> Result<OnnxSeg, String> {
        let s = Session::load(path)?;
        if s.inputs().len() != 1 || s.inputs()[0].name != "input_values" {
            return Err("this is not the speaker segmentation model".to_string());
        }
        Ok(OnnxSeg(s))
    }
}

impl SegNet for OnnxSeg {
    fn scores(&self, window: Vec<f32>, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let x = Tensor::of_f32(vec![1, 1, WINDOW], window);
        let out = self.0.run(&[("input_values", x)], 0, cancel)?;
        let (_, t) = out.first().ok_or("the segmentation model gave no output")?;
        Ok(t.f32s()?.to_vec())
    }
}

/// The last tensor before the pooling in `voxceleb_resnet34_LM.onnx`: `[1, 256, 10, frames / 8]`. The names were read from the header of the
/// file at the revision in `catalog.rs`; the hash of the file is checked, so they cannot change under us.
pub(crate) const TRUNK: &str = "343";

pub(crate) struct OnnxEmb {
    session: Session,
    /// `[out, stats]`, row-major
    weight: Vec<f32>,
    bias: Vec<f32>,
    /// what the graph subtracts at the end
    mean: Vec<f32>,
}

impl OnnxEmb {
    pub fn load(path: &Path) -> Result<OnnxEmb, String> {
        let s = Session::load(path)?;
        let get = |n: &str| -> Result<Vec<f32>, String> { Ok(s.initializer(n).ok_or_else(|| format!("this is not the speaker vector model (no {n})"))?.f32s()?.to_vec()) };
        let (weight, bias, mean) = (get("model.seg_1.weight")?, get("model.seg_1.bias")?, get("mean_vec")?);
        if bias.is_empty() || mean.len() != bias.len() || weight.is_empty() || weight.len() % bias.len() != 0 {
            return Err("this is not the speaker vector model (wrong sizes)".to_string());
        }
        Ok(OnnxEmb { session: s, weight, bias, mean })
    }

    /// The vector the graph itself gives, for the real-file test.
    #[cfg(test)]
    pub fn whole_graph(&self, feats: Vec<f32>, frames: usize, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let out = self.session.run(&[("feats", Tensor::of_f32(vec![1, frames, MELS], feats))], 0, cancel)?;
        Ok(out.first().ok_or("no output")?.1.f32s()?.to_vec())
    }
}

impl EmbNet for OnnxEmb {
    fn trunk(&self, feats: Vec<f32>, frames: usize, cancel: &AtomicBool) -> Result<(usize, usize, Vec<f32>), String> {
        let x = Tensor::of_f32(vec![1, frames, MELS], feats);
        let (_, mut kept) = self.session.run_with_trace(&[("feats", x)], 0, cancel, &[TRUNK])?;
        let t = kept.pop().ok_or("the speaker vector model has no trunk output")?.1;
        let [1, c, f, n] = t.shape[..] else {
            return Err(format!("the trunk of the speaker vector model has the shape {:?}", t.shape));
        };
        if c * f * 2 * self.bias.len() != self.weight.len() {
            return Err("the speaker vector model does not fit its own pooling".to_string());
        }
        Ok((c * f, n, t.f32s()?.to_vec()))
    }

    fn project(&self, stats: &[f32]) -> Result<Vec<f32>, String> {
        if stats.len() * self.bias.len() != self.weight.len() {
            return Err("the statistics do not fit the speaker vector model".to_string());
        }
        Ok(self.weight.chunks_exact(stats.len()).zip(&self.bias).zip(&self.mean).map(|((row, b), m)| row.iter().zip(stats).map(|(a, s)| a * s).sum::<f32>() + b - m).collect())
    }
}
