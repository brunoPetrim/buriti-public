//! CLIP ViT-B/32 (LAION-2B, MIT) in Rust: the preprocessing of a picture, the vision transformer and the text side, both
//! ending in one normalised 512-number vector; the closeness of a picture and a text is their dot product.
//! The text transformer is the one of image generation (`imagegen::clip`). Weights: a Hugging Face `CLIPModel`
//! `model.safetensors`. Only synthetic models were ever run (no real weights): see the decision entry.

use std::path::Path;

use crate::imagegen::{
    clip::{ClipConfig, ClipTextEncoder},
    clip_tokenizer::{ClipTokenizer, EOS_ID},
    ops::{self, Tensor},
    weights::Weights,
};

/// `preprocessor_config.json` of the checkpoint.
pub const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Pillow's bicubic kernel (a = -0.5).
fn cubic(x: f64) -> f64 {
    let a = if super::plant(6) { -0.75 } else { -0.5 };
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// For each of `out` positions over `[from, from+len)` of a line of `size` samples: first index and normalised weights
/// (antialiased: the support grows when shrinking, as in Pillow).
fn weights(size: usize, from: f64, len: f64, out: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = len / out as f64;
    let fs = scale.max(1.0);
    (0..out)
        .map(|i| {
            let center = from + (i as f64 + 0.5) * scale;
            let lo = ((center - 2.0 * fs + 0.5).floor().max(0.0) as usize).min(size - 1);
            let hi = ((center + 2.0 * fs + 0.5).floor().max(0.0) as usize).clamp(lo + 1, size);
            let w: Vec<f64> = (lo..hi).map(|k| cubic((k as f64 + 0.5 - center) / fs)).collect();
            let sum: f64 = w.iter().sum();
            let sum = if sum == 0.0 { 1.0 } else { sum };
            (lo, w.iter().map(|v| (v / sum) as f32).collect())
        })
        .collect()
}

/// RGB (`w` x `h`) to the network input `[1,3,side,side]`: the centred square of the short side, resized (bicubic) and
/// normalised. Equivalent to "resize the short side, then centre crop" without building a huge intermediate picture.
pub fn preprocess(rgb: &[u8], w: usize, h: usize, side: usize) -> Result<Tensor, String> {
    if w == 0 || h == 0 || side == 0 || Some(rgb.len()) != w.checked_mul(h).and_then(|n| n.checked_mul(3)) {
        return Err("invalid picture".into());
    }
    let short = w.min(h) as f64;
    let (cw, ch) = if super::plant(8) { (w as f64, h as f64) } else { (short, short) };
    let wx = weights(w, (w as f64 - cw) / 2.0, cw, side);
    let wy = weights(h, (h as f64 - ch) / 2.0, ch, side);
    let mut out = Tensor::zeros(&[1, 3, side, side]);
    let mut mid = vec![0f32; side * 3];
    for (y, (ylo, yw)) in wy.iter().enumerate() {
        mid.iter_mut().for_each(|v| *v = 0.0);
        for (k, &cy) in yw.iter().enumerate() {
            let row = &rgb[(ylo + k) * w * 3..(ylo + k + 1) * w * 3];
            for (x, (xlo, xw)) in wx.iter().enumerate() {
                for (j, &cx) in xw.iter().enumerate() {
                    for c in 0..3 {
                        mid[x * 3 + c] += cy * cx * row[(xlo + j) * 3 + c] as f32;
                    }
                }
            }
        }
        for x in 0..side {
            for c in 0..3 {
                let v = mid[x * 3 + c].clamp(0.0, 255.0) / 255.0;
                let v = if super::plant(7) { v } else { (v - MEAN[c]) / STD[c] };
                out.data[(c * side + y) * side + x] = v;
            }
        }
    }
    Ok(out)
}

pub fn normalize(v: &mut [f32]) {
    if super::plant(10) {
        return;
    }
    let n = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as f32;
    if n > 0.0 && n.is_finite() {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub patch: usize,
    pub image: usize,
    pub eps: f32,
}

impl VisionConfig {
    /// Sizes from the tensor shapes (64 numbers per head, as in every CLIP vision tower).
    pub fn detect(w: &Weights) -> Result<VisionConfig, String> {
        let need = |n: &str, dims: usize| w.shape(n).filter(|s| s.len() == dims).ok_or_else(|| format!("missing or unexpected tensor {n}"));
        let p = need("vision_model.embeddings.patch_embedding.weight", 4)?;
        let pos = need("vision_model.embeddings.position_embedding.weight", 2)?;
        let (width, patch) = (p[0], p[2]);
        let grid = (pos[0].saturating_sub(1) as f64).sqrt().round() as usize;
        if width == 0 || patch == 0 || grid == 0 || grid * grid + 1 != pos[0] || pos[1] != width {
            return Err("the vision tower has unexpected shapes".into());
        }
        let mut layers = 0;
        while w.has(&format!("vision_model.encoder.layers.{layers}.layer_norm1.weight")) {
            layers += 1;
        }
        if layers == 0 {
            return Err("the vision tower has no transformer layers".into());
        }
        Ok(VisionConfig { width, layers, heads: (width / 64).max(1), patch, image: grid * patch, eps: 1e-5 })
    }
}

fn layer(w: &Weights, c: &VisionConfig, i: usize, x: &Tensor) -> Result<Tensor, String> {
    let t = |rest: &str| w.get(&format!("vision_model.encoder.layers.{i}.{rest}"));
    let h = ops::layer_norm(x, &t("layer_norm1.weight")?, &t("layer_norm1.bias")?, c.eps)?;
    let q = ops::linear(&h, &t("self_attn.q_proj.weight")?, Some(&t("self_attn.q_proj.bias")?))?;
    let k = ops::linear(&h, &t("self_attn.k_proj.weight")?, Some(&t("self_attn.k_proj.bias")?))?;
    let v = ops::linear(&h, &t("self_attn.v_proj.weight")?, Some(&t("self_attn.v_proj.bias")?))?;
    let a = ops::attention(&q, &k, &v, c.heads, super::plant(1))?;
    let o = ops::linear(&a, &t("self_attn.out_proj.weight")?, Some(&t("self_attn.out_proj.bias")?))?;
    let x = ops::add(x, &o)?;
    let h = ops::layer_norm(&x, &t("layer_norm2.weight")?, &t("layer_norm2.bias")?, c.eps)?;
    let mut h = ops::linear(&h, &t("mlp.fc1.weight")?, Some(&t("mlp.fc1.bias")?))?;
    // LAION's ViT-B/32 uses the exact GELU (config.json `hidden_act: gelu`), not OpenAI's quick one
    if super::plant(5) {
        ops::quick_gelu_inplace(&mut h);
    } else {
        ops::gelu_inplace(&mut h);
    }
    let h = ops::linear(&h, &t("mlp.fc2.weight")?, Some(&t("mlp.fc2.bias")?))?;
    ops::add(&x, &h)
}

/// The normalised vector of a preprocessed picture `[1,3,image,image]`.
pub fn image_vector(w: &Weights, c: &VisionConfig, pixels: &Tensor) -> Result<Vec<f32>, String> {
    let d = c.width;
    if pixels.shape != [1, 3, c.image, c.image] || d % c.heads != 0 {
        return Err("the picture does not fit the model".into());
    }
    let patches = ops::conv2d(pixels, &w.get("vision_model.embeddings.patch_embedding.weight")?, None, c.patch, 0)?;
    let tokens = ops::nchw_to_tokens(&patches)?;
    let n = tokens.numel() / d + 1;
    let class = w.get("vision_model.embeddings.class_embedding")?.to_f32();
    let pos = w.get("vision_model.embeddings.position_embedding.weight")?.to_f32();
    if class.len() != d || pos.len() != n * d {
        return Err("the vision embeddings have unexpected sizes".into());
    }
    let mut x = class;
    x.extend_from_slice(&tokens.data);
    x.iter_mut().zip(&pos).for_each(|(a, b)| *a += *b);
    let mut x = Tensor::new(vec![1, n, d], x)?;
    if !super::plant(3) {
        // the Hugging Face name keeps a typo ("layrnorm")
        x = ops::layer_norm(&x, &w.get("vision_model.pre_layrnorm.weight")?, &w.get("vision_model.pre_layrnorm.bias")?, c.eps)?;
    }
    for i in 0..c.layers {
        x = layer(w, c, i, &x)?;
    }
    let at = if super::plant(2) { n - 1 } else { 0 };
    let mut row = Tensor::new(vec![1, 1, d], x.data[at * d..(at + 1) * d].to_vec())?;
    if !super::plant(4) {
        row = ops::layer_norm(&row, &w.get("vision_model.post_layernorm.weight")?, &w.get("vision_model.post_layernorm.bias")?, c.eps)?;
    }
    let mut out = ops::linear(&row, &w.get("visual_projection.weight")?, None)?.data;
    normalize(&mut out);
    Ok(out)
}

/// The loaded model folder (`model.safetensors`, `vocab.json`, `merges.txt`).
pub struct Clip {
    weights: Weights,
    vision: VisionConfig,
    tokenizer: ClipTokenizer,
}

impl Clip {
    pub fn open(dir: &Path) -> Result<Clip, String> {
        let weights = Weights::open(&dir.join("model.safetensors"))?;
        let vision = VisionConfig::detect(&weights)?;
        let tokenizer = ClipTokenizer::from_files(&dir.join("vocab.json"), &dir.join("merges.txt"), EOS_ID)?;
        Ok(Clip { weights, vision, tokenizer })
    }

    /// Side of the square picture the model takes.
    pub fn side(&self) -> usize {
        self.vision.image
    }

    pub fn picture(&self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>, String> {
        image_vector(&self.weights, &self.vision, &preprocess(rgb, w, h, self.side())?)
    }

    pub fn text(&self, query: &str) -> Result<Vec<f32>, String> {
        let ids = self.tokenizer.encode(query);
        let cfg = ClipConfig::detect(&self.weights, "text_model.")?;
        let encoder = ClipTextEncoder::new(&self.weights, cfg, "text_model.")?;
        // the pooled output: last layer, final norm, the row of the end token, then `text_projection`
        let (_, pooled) = encoder.encode_xl(&ids, ClipTokenizer::eos_index(&ids), Some("text_projection.weight"))?;
        let mut v = pooled.ok_or("no pooled text vector")?.data;
        normalize(&mut v);
        Ok(v)
    }
}
