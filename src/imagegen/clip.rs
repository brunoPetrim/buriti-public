//! CLIP text encoder (`CLIPTextModel`) for image generation: token and position embeddings, causal
//! pre-norm transformer, final layer norm. Returns the hidden states of ALL positions as f32
//! `[1, T, width]` (the cross-attention context of the UNet).
//!
//! SD-Turbo / SD 2.x use OpenCLIP ViT-H/14 as exported by diffusers: 23 layers (the last of the 24
//! original layers is dropped in the file, which is what the "penultimate hidden state" of the original
//! code means), width 1024, 16 heads, MLP 4096, exact (erf) GELU, layer norm eps 1e-5, and the
//! `final_layer_norm` IS applied (stable-diffusion.cpp does the same: it runs 23 of 24 layers, then the
//! final norm). SD 1.x uses OpenAI CLIP ViT-L/14: 12 layers, width 768, quick GELU, final norm applied.
//!
//! Weights are read through `Weights` (f16/bf16/f32 safetensors, tile by tile inside `ops::linear`); the
//! token embedding table is read row by row, never expanded.

use super::clip_tokenizer::plant;
use super::ops::{self, Tensor};
use super::weights::{WTensor, Weights};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// exact erf GELU (OpenCLIP)
    Gelu,
    /// x * sigmoid(1.702 x) (OpenAI CLIP)
    QuickGelu,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClipConfig {
    pub vocab: usize,
    pub positions: usize,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp: usize,
    pub act: Act,
    pub eps: f32,
    pub final_norm: bool,
}

impl ClipConfig {
    /// The SD-Turbo / SD 2.x text encoder as stored by diffusers (23 layers).
    pub fn openclip_h_diffusers() -> ClipConfig {
        ClipConfig { vocab: 49408, positions: 77, width: 1024, layers: 23, heads: 16, mlp: 4096, act: Act::Gelu, eps: 1e-5, final_norm: true }
    }

    /// Read the sizes from the tensor shapes. `prefix` is `"text_model."` for the diffusers layout.
    /// The activation follows the width (768 = OpenAI CLIP with quick GELU, otherwise GELU); the head
    /// size is 64 in every CLIP text model.
    pub fn detect(w: &Weights, prefix: &str) -> Result<ClipConfig, String> {
        let tok = w
            .shape(&format!("{prefix}embeddings.token_embedding.weight"))
            .ok_or_else(|| format!("missing tensor {prefix}embeddings.token_embedding.weight"))?;
        let pos = w
            .shape(&format!("{prefix}embeddings.position_embedding.weight"))
            .ok_or_else(|| format!("missing tensor {prefix}embeddings.position_embedding.weight"))?;
        if tok.len() != 2 || pos.len() != 2 || tok[1] != pos[1] {
            return Err("the text encoder embeddings have unexpected shapes".into());
        }
        let width = tok[1];
        let mut layers = 0;
        while w.has(&format!("{prefix}encoder.layers.{layers}.layer_norm1.weight")) {
            layers += 1;
        }
        if layers == 0 {
            return Err("the text encoder has no transformer layers".into());
        }
        let fc1 = w
            .shape(&format!("{prefix}encoder.layers.0.mlp.fc1.weight"))
            .ok_or("missing tensor encoder.layers.0.mlp.fc1.weight")?;
        if fc1.len() != 2 || fc1[1] != width {
            return Err("the text encoder layer shapes are unexpected".into());
        }
        Ok(ClipConfig {
            vocab: tok[0],
            positions: pos[0],
            width,
            layers,
            heads: (width / 64).max(1),
            mlp: fc1[0],
            act: if width == 768 { Act::QuickGelu } else { Act::Gelu },
            eps: 1e-5,
            final_norm: w.has(&format!("{prefix}final_layer_norm.weight")),
        })
    }
}

pub struct ClipTextEncoder<'w> {
    w: &'w Weights,
    cfg: ClipConfig,
    prefix: String,
}

fn get<'a>(w: &'a Weights, name: &str, shape: &[usize]) -> Result<WTensor<'a>, String> {
    let t = w.get(name)?;
    if t.shape != shape {
        return Err(format!("tensor {name} has shape {:?}, expected {:?}", t.shape, shape));
    }
    Ok(t)
}

impl<'w> ClipTextEncoder<'w> {
    /// Checks that every tensor exists with the right shape, so `encode` cannot fail halfway.
    pub fn new(w: &'w Weights, cfg: ClipConfig, prefix: &str) -> Result<Self, String> {
        let (d, m) = (cfg.width, cfg.mlp);
        get(w, &format!("{prefix}embeddings.token_embedding.weight"), &[cfg.vocab, d])?;
        get(w, &format!("{prefix}embeddings.position_embedding.weight"), &[cfg.positions, d])?;
        for i in 0..cfg.layers {
            let l = format!("{prefix}encoder.layers.{i}.");
            for n in ["layer_norm1", "layer_norm2"] {
                get(w, &format!("{l}{n}.weight"), &[d])?;
                get(w, &format!("{l}{n}.bias"), &[d])?;
            }
            for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                get(w, &format!("{l}self_attn.{n}.weight"), &[d, d])?;
                get(w, &format!("{l}self_attn.{n}.bias"), &[d])?;
            }
            get(w, &format!("{l}mlp.fc1.weight"), &[m, d])?;
            get(w, &format!("{l}mlp.fc1.bias"), &[m])?;
            get(w, &format!("{l}mlp.fc2.weight"), &[d, m])?;
            get(w, &format!("{l}mlp.fc2.bias"), &[d])?;
        }
        if cfg.final_norm {
            get(w, &format!("{prefix}final_layer_norm.weight"), &[d])?;
            get(w, &format!("{prefix}final_layer_norm.bias"), &[d])?;
        }
        if cfg.heads == 0 || d % cfg.heads != 0 {
            return Err("the width is not divisible by the number of heads".into());
        }
        Ok(ClipTextEncoder { w, cfg, prefix: prefix.to_string() })
    }

    pub fn config(&self) -> &ClipConfig {
        &self.cfg
    }

    fn n(&self, rest: &str) -> String {
        format!("{}{}", self.prefix, rest)
    }

    /// Token plus position embeddings of `ids`: `[1, ids.len(), width]`.
    fn embed(&self, ids: &[u32]) -> Result<Tensor, String> {
        let c = &self.cfg;
        let t = ids.len();
        if t == 0 || t > c.positions {
            return Err(format!("the prompt has {t} tokens, the encoder takes 1 to {}", c.positions));
        }
        let d = c.width;
        let tok = self.w.get(&self.n("embeddings.token_embedding.weight"))?;
        let pos = self.w.get(&self.n("embeddings.position_embedding.weight"))?;
        let mut x = vec![0f32; t * d];
        let mut row = vec![0f32; d];
        for (i, &id) in ids.iter().enumerate() {
            if id as usize >= c.vocab {
                return Err(format!("token id {id} is outside the vocabulary"));
            }
            tok.read_f32(id as usize * d, &mut row);
            let o = &mut x[i * d..(i + 1) * d];
            o.copy_from_slice(&row);
            pos.read_f32(i * d, &mut row);
            for (a, b) in o.iter_mut().zip(&row) {
                *a += *b;
            }
        }
        Tensor::new(vec![1, t, d], x)
    }

    /// SDXL conditioning (`StableDiffusionXLPipeline.encode_prompt`): the PENULTIMATE hidden state, `hidden_states[-2]` of the
    /// transformers library = the output of layer N-1 of N, BEFORE the final layer norm. With `projection` (the name of the
    /// `CLIPTextModelWithProjection` tensor, `text_projection.weight`, `[out, width]`, no bias) it also returns the pooled embedding: the
    /// last layer, the final layer norm, the row at `eos` (the position of the end token), then the projection; `[1, 1, out]`.
    pub fn encode_xl(&self, ids: &[u32], eos: usize, projection: Option<&str>) -> Result<(Tensor, Option<Tensor>), String> {
        let c = &self.cfg;
        if c.layers < 2 {
            return Err("the text encoder has too few layers for the penultimate hidden state".into());
        }
        if eos >= ids.len() {
            return Err("the end-token position is outside the prompt".into());
        }
        let mut x = self.embed(ids)?;
        for i in 0..c.layers - 1 {
            x = self.layer(i, &x)?;
        }
        let penultimate = x.clone();
        let pooled = match projection {
            None => None,
            Some(pname) => {
                if !c.final_norm {
                    return Err("the pooled embedding needs the final layer norm of the text encoder".into());
                }
                let d = c.width;
                let full = self.layer(c.layers - 1, &x)?;
                drop(x);
                let normed = ops::layer_norm(&full, &self.w.get(&self.n("final_layer_norm.weight"))?, &self.w.get(&self.n("final_layer_norm.bias"))?, c.eps)?;
                let at = if super::sdxl::plant(7) { ids.len() - 1 } else { eos };
                let row = Tensor::new(vec![1, 1, d], normed.data[at * d..(at + 1) * d].to_vec())?;
                let proj = self.w.get(pname)?;
                if proj.shape.len() != 2 || proj.shape[1] != d {
                    return Err(format!("tensor {pname} has shape {:?}, expected [out, {d}]", proj.shape));
                }
                if super::sdxl::plant(8) {
                    Some(row)
                } else {
                    Some(ops::linear(&row, &proj, None)?)
                }
            }
        };
        let hidden = if super::sdxl::plant(5) {
            // planted: the last layer instead of the penultimate one
            self.layer(c.layers - 1, &penultimate)?
        } else if super::sdxl::plant(6) {
            ops::layer_norm(&penultimate, &self.w.get(&self.n("final_layer_norm.weight"))?, &self.w.get(&self.n("final_layer_norm.bias"))?, c.eps)?
        } else {
            penultimate
        };
        Ok((hidden, pooled))
    }

    /// `ids`: token ids (at most `positions`, normally 77). Returns `[1, ids.len(), width]`.
    pub fn encode(&self, ids: &[u32]) -> Result<Tensor, String> {
        let c = &self.cfg;
        let t = ids.len();
        if t == 0 || t > c.positions {
            return Err(format!("the prompt has {t} tokens, the encoder takes 1 to {}", c.positions));
        }
        let mut x = self.embed(ids)?;
        let mut before_last = None;
        for i in 0..c.layers {
            if i + 1 == c.layers && plant("clip_wrong_hidden") {
                before_last = Some(x.clone());
            }
            x = self.layer(i, &x)?;
        }
        if let Some(prev) = before_last {
            x = prev;
        }
        if c.final_norm && !plant("clip_skip_final_norm") {
            x = ops::layer_norm(&x, &self.w.get(&self.n("final_layer_norm.weight"))?, &self.w.get(&self.n("final_layer_norm.bias"))?, c.eps)?;
        }
        Ok(x)
    }

    fn layer(&self, i: usize, x: &Tensor) -> Result<Tensor, String> {
        let c = &self.cfg;
        let p = |rest: &str| self.n(&format!("encoder.layers.{i}.{rest}"));
        let w = |rest: &str| self.w.get(&p(rest));
        let h = ops::layer_norm(x, &w("layer_norm1.weight")?, &w("layer_norm1.bias")?, c.eps)?;
        let q = ops::linear(&h, &w("self_attn.q_proj.weight")?, Some(&w("self_attn.q_proj.bias")?))?;
        let k = ops::linear(&h, &w("self_attn.k_proj.weight")?, Some(&w("self_attn.k_proj.bias")?))?;
        let v = ops::linear(&h, &w("self_attn.v_proj.weight")?, Some(&w("self_attn.v_proj.bias")?))?;
        let a = ops::attention(&q, &k, &v, c.heads, !plant("clip_no_causal"))?;
        let o = ops::linear(&a, &w("self_attn.out_proj.weight")?, Some(&w("self_attn.out_proj.bias")?))?;
        let x = ops::add(x, &o)?;
        let h = ops::layer_norm(&x, &w("layer_norm2.weight")?, &w("layer_norm2.bias")?, c.eps)?;
        let mut h = ops::linear(&h, &w("mlp.fc1.weight")?, Some(&w("mlp.fc1.bias")?))?;
        let quick = matches!(c.act, Act::QuickGelu) != plant("clip_wrong_act");
        if quick {
            ops::quick_gelu_inplace(&mut h);
        } else {
            ops::gelu_inplace(&mut h);
        }
        let h = ops::linear(&h, &w("mlp.fc2.weight")?, Some(&w("mlp.fc2.bias")?))?;
        ops::add(&x, &h)
    }
}

#[cfg(test)]
#[path = "clip_tests.rs"]
pub(crate) mod tests;
