//! The FLUX.2 klein diffusion transformer over a GGUF file with the original (Black Forest Labs) tensor names, as the community
//! quantized files ship them: `img_in`, `txt_in`, `time_in`, three shared modulation matrices, `double_blocks` (separate image
//! and text streams, one joint attention), `single_blocks` (one stream, attention and MLP side by side in fused matrices) and
//! `final_layer`. The matrices stay quantized in the mapped file and are read 64 rows at a time (`videogen::wan_weights::linear`);
//! activations are f32. The sizes (width, heads, layer counts) are read from the tensor shapes, so a small synthetic model runs
//! the same code as the 4B one.
//!
//! Names verified against the headers of `flux-2-klein-4b-Q4_K_M.gguf` (unsloth, 149 tensors) and `-Q4_0.gguf` (leejet),
//! read over HTTP Range on 2026-12-19. No bias anywhere. Order of the fused matrices: `qkv` = Q, K, V rows; `linear1` = Q, K, V,
//! then the two halves of the MLP input; `linear2` = attention output, then MLP output. The last modulation is (shift, scale),
//! the original order (the diffusers file swaps the two).
//!
//! Not supported: the diffusers tensor names, guidance embeddings (FLUX.2 [dev]), reference images.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::videogen::wan_attn::attention;
use crate::videogen::wan_weights::{linear, WanStore};

use super::plant;
use super::sampler::{timestep_embedding, Rope};

const EPS: f32 = 1e-6;

/// Sizes read from the tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DitConfig {
    /// width of the transformer
    pub dim: usize,
    pub head_dim: usize,
    pub heads: usize,
    /// hidden width of the MLP (each of the two SwiGLU halves)
    pub mlp: usize,
    /// latent channels of one image token
    pub in_channels: usize,
    /// width of one text position
    pub text_dim: usize,
    pub time_channels: usize,
    pub double_blocks: usize,
    pub single_blocks: usize,
}

pub struct Dit<'a> {
    w: WanStore<'a>,
    pub cfg: DitConfig,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// LayerNorm without weights, then `* (1 + scale) + shift`, row by row.
fn modulated_norm(x: &[f32], dim: usize, shift: &[f32], scale: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    out.par_chunks_mut(dim).zip(x.par_chunks(dim)).for_each(|(o, r)| {
        let mean = r.iter().map(|v| *v as f64).sum::<f64>() / dim as f64;
        let var = r.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (var + EPS as f64).sqrt();
        for i in 0..dim {
            o[i] = ((r[i] as f64 - mean) * inv) as f32 * (1.0 + scale[i]) + shift[i];
        }
    });
    out
}

/// RMSNorm per head: `x / sqrt(mean(x^2) + eps) * weight`.
fn rms_norm_heads(x: &mut [f32], weight: &[f32]) {
    if plant(14) {
        return;
    }
    let d = weight.len();
    x.par_chunks_mut(d).for_each(|h| {
        let ms = h.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + EPS).sqrt();
        for (v, w) in h.iter_mut().zip(weight) {
            *v *= inv * w;
        }
    });
}

/// `x [t, 2 m]` to `[t, m]`: `silu(first half) * second half`.
fn swiglu(x: &[f32], m: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len() / 2];
    out.par_chunks_mut(m).zip(x.par_chunks(2 * m)).for_each(|(o, r)| {
        for i in 0..m {
            o[i] = if plant(3) { r[i] * silu(r[m + i]) } else { silu(r[i]) * r[m + i] };
        }
    });
    out
}

/// The columns `[from, from + width)` of a matrix of `stride` columns.
fn columns(x: &[f32], stride: usize, from: usize, width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() / stride * width);
    for r in x.chunks_exact(stride) {
        out.extend_from_slice(&r[from..from + width]);
    }
    out
}

/// `x += gate * y`, the gate one value per channel.
fn add_gated(x: &mut [f32], y: &[f32], gate: &[f32]) {
    let d = gate.len();
    x.par_chunks_mut(d).zip(y.par_chunks(d)).for_each(|(a, b)| {
        for i in 0..d {
            a[i] += gate[i] * b[i];
        }
    });
}

impl<'a> Dit<'a> {
    /// Reads the sizes from the shapes and checks every tensor the forward pass will ask for.
    pub fn new(w: WanStore<'a>) -> Result<Dit<'a>, String> {
        let shape2 = |name: &str| -> Result<(usize, usize), String> {
            match w.get(name)?.shape.as_slice() {
                [a, b] => Ok((*a, *b)),
                s => Err(format!("tensor {name} must be a matrix, found {s:?}")),
            }
        };
        let (dim, in_channels) = shape2("img_in.weight")?;
        let (_, text_dim) = shape2("txt_in.weight")?;
        let (_, time_channels) = shape2("time_in.in_layer.weight")?;
        let head_dim = w.get("double_blocks.0.img_attn.norm.query_norm.scale")?.numel();
        let (mlp_in, _) = shape2("double_blocks.0.img_mlp.0.weight")?;
        if head_dim == 0 || dim % head_dim != 0 || mlp_in % 2 != 0 || time_channels % 2 != 0 || dim == 0 || in_channels == 0 {
            return Err("the image transformer file has sizes this engine cannot use".into());
        }
        let count = |prefix: &str, probe: &str| (0..).take_while(|i| w.has(&format!("{prefix}.{i}.{probe}"))).count();
        let cfg = DitConfig {
            dim,
            head_dim,
            heads: dim / head_dim,
            mlp: mlp_in / 2,
            in_channels,
            text_dim,
            time_channels,
            double_blocks: count("double_blocks", "img_attn.qkv.weight"),
            single_blocks: count("single_blocks", "linear1.weight"),
        };
        let d = cfg.dim;
        let m = cfg.mlp;
        let check = |name: &str, shape: &[usize]| w.expect(name, shape).map(|_| ());
        check("img_in.weight", &[d, cfg.in_channels])?;
        check("txt_in.weight", &[d, cfg.text_dim])?;
        check("time_in.in_layer.weight", &[d, cfg.time_channels])?;
        check("time_in.out_layer.weight", &[d, d])?;
        check("double_stream_modulation_img.lin.weight", &[6 * d, d])?;
        check("double_stream_modulation_txt.lin.weight", &[6 * d, d])?;
        check("single_stream_modulation.lin.weight", &[3 * d, d])?;
        check("final_layer.adaLN_modulation.1.weight", &[2 * d, d])?;
        check("final_layer.linear.weight", &[cfg.in_channels, d])?;
        for i in 0..cfg.double_blocks {
            for side in ["img", "txt"] {
                let p = format!("double_blocks.{i}.{side}");
                check(&format!("{p}_attn.qkv.weight"), &[3 * d, d])?;
                check(&format!("{p}_attn.proj.weight"), &[d, d])?;
                check(&format!("{p}_attn.norm.query_norm.scale"), &[cfg.head_dim])?;
                check(&format!("{p}_attn.norm.key_norm.scale"), &[cfg.head_dim])?;
                check(&format!("{p}_mlp.0.weight"), &[2 * m, d])?;
                check(&format!("{p}_mlp.2.weight"), &[d, m])?;
            }
        }
        for i in 0..cfg.single_blocks {
            let p = format!("single_blocks.{i}");
            check(&format!("{p}.linear1.weight"), &[3 * d + 2 * m, d])?;
            check(&format!("{p}.linear2.weight"), &[d, d + m])?;
            check(&format!("{p}.norm.query_norm.scale"), &[cfg.head_dim])?;
            check(&format!("{p}.norm.key_norm.scale"), &[cfg.head_dim])?;
        }
        Ok(Dit { w, cfg })
    }

    fn mul(&self, x: &[f32], t: usize, name: &str) -> Result<Vec<f32>, String> {
        let w = self.w.get(name)?;
        let out = *w.shape.first().ok_or("empty weight")?;
        let mut y = vec![0f32; t * out];
        linear(x, t, w, None, &mut y)?;
        Ok(y)
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, String> {
        self.w.get(name)?.to_f32()
    }

    /// The velocity of the flow at noise level `t / 1000`: `img [rows * cols, in_channels]`, `txt [n_txt, text_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, img: &[f32], txt: &[f32], rows: usize, cols: usize, t: f64, cancel: &AtomicBool, progress: &dyn Fn(f32)) -> Result<Vec<f32>, String> {
        let c = self.cfg;
        let d = c.dim;
        let n_img = rows * cols;
        if n_img == 0 || img.len() != n_img * c.in_channels || txt.is_empty() || txt.len() % c.text_dim != 0 {
            return Err("the image transformer got inputs of the wrong size".into());
        }
        let n_txt = txt.len() / c.text_dim;
        let n = n_txt + n_img;
        let rope = Rope::new(c.head_dim, n_txt, rows, cols)?;
        let stop = |cancel: &AtomicBool| if cancel.load(Ordering::SeqCst) { Err("cancelled".to_string()) } else { Ok(()) };

        // timestep embedding and the three shared modulation vectors
        let emb = timestep_embedding(t, c.time_channels);
        let mut h = self.mul(&emb, 1, "time_in.in_layer.weight")?;
        h.iter_mut().for_each(|v| *v = silu(*v));
        let temb = self.mul(&h, 1, "time_in.out_layer.weight")?;
        let act: Vec<f32> = temb.iter().map(|v| silu(*v)).collect();
        let mod_img = self.mul(&act, 1, "double_stream_modulation_img.lin.weight")?;
        let mod_txt = self.mul(&act, 1, "double_stream_modulation_txt.lin.weight")?;
        let mod_one = self.mul(&act, 1, "single_stream_modulation.lin.weight")?;
        let part = |m: &[f32], i: usize| -> Vec<f32> { m[i * d..(i + 1) * d].to_vec() };

        let mut x_img = self.mul(img, n_img, "img_in.weight")?;
        let mut x_txt = self.mul(txt, n_txt, "txt_in.weight")?;
        let total = (c.double_blocks + c.single_blocks + 1) as f32;

        for i in 0..c.double_blocks {
            stop(cancel)?;
            progress(i as f32 / total);
            // Q, K, V of each stream, normed per head
            let qkv = |x: &[f32], m: &[f32], count: usize, side: &str| -> Result<[Vec<f32>; 3], String> {
                let p = format!("double_blocks.{i}.{side}_attn");
                let normed = modulated_norm(x, d, &part(m, 0), &part(m, 1));
                let y = self.mul(&normed, count, &format!("{p}.qkv.weight"))?;
                let mut q = columns(&y, 3 * d, 0, d);
                let mut k = columns(&y, 3 * d, d, d);
                let v = columns(&y, 3 * d, 2 * d, d);
                if plant(13) {
                    std::mem::swap(&mut q, &mut k);
                }
                rms_norm_heads(&mut q, &self.vector(&format!("{p}.norm.query_norm.scale"))?);
                rms_norm_heads(&mut k, &self.vector(&format!("{p}.norm.key_norm.scale"))?);
                Ok([q, k, v])
            };
            let a = qkv(&x_txt, &mod_txt, n_txt, "txt")?;
            let b = qkv(&x_img, &mod_img, n_img, "img")?;
            // one attention over [text, image]
            let join = |u: &[f32], v: &[f32]| -> Vec<f32> { if plant(4) { [v, u].concat() } else { [u, v].concat() } };
            let mut q = join(&a[0], &b[0]);
            let mut k = join(&a[1], &b[1]);
            let v = join(&a[2], &b[2]);
            rope.apply(&mut q)?;
            rope.apply(&mut k)?;
            let mut out = vec![0f32; n * d];
            attention(&q, &k, &v, n, n, c.heads, c.head_dim, &mut out, cancel)?;
            let (o_txt, o_img) = out.split_at(n_txt * d);

            for (x, o, m, count, side) in [(&mut x_img, o_img, &mod_img, n_img, "img"), (&mut x_txt, o_txt, &mod_txt, n_txt, "txt")] {
                let p = format!("double_blocks.{i}.{side}");
                let y = self.mul(o, count, &format!("{p}_attn.proj.weight"))?;
                add_gated(x, &y, &part(m, 2));
                let normed = modulated_norm(x, d, &part(m, 3), &part(m, 4));
                let up = self.mul(&normed, count, &format!("{p}_mlp.0.weight"))?;
                let y = self.mul(&swiglu(&up, c.mlp), count, &format!("{p}_mlp.2.weight"))?;
                let gate = if plant(5) && side == "img" { vec![1.0; d] } else { part(m, 5) };
                add_gated(x, &y, &gate);
            }
        }

        let mut x = x_txt;
        x.extend_from_slice(&x_img);
        drop(x_img);
        let (shift, scale, gate) = (part(&mod_one, 0), part(&mod_one, 1), part(&mod_one, 2));
        let stride = 3 * d + 2 * c.mlp;
        for i in 0..c.single_blocks {
            stop(cancel)?;
            progress((c.double_blocks + i) as f32 / total);
            let p = format!("single_blocks.{i}");
            let normed = modulated_norm(&x, d, &shift, &scale);
            let y = self.mul(&normed, n, &format!("{p}.linear1.weight"))?;
            drop(normed);
            let mut q = columns(&y, stride, 0, d);
            let mut k = columns(&y, stride, d, d);
            let v = columns(&y, stride, 2 * d, d);
            let up = columns(&y, stride, 3 * d, 2 * c.mlp);
            drop(y);
            rms_norm_heads(&mut q, &self.vector(&format!("{p}.norm.query_norm.scale"))?);
            rms_norm_heads(&mut k, &self.vector(&format!("{p}.norm.key_norm.scale"))?);
            rope.apply(&mut q)?;
            rope.apply(&mut k)?;
            let mut out = vec![0f32; n * d];
            attention(&q, &k, &v, n, n, c.heads, c.head_dim, &mut out, cancel)?;
            drop((q, k, v));
            let mlp = swiglu(&up, c.mlp);
            let mut both = Vec::with_capacity(n * (d + c.mlp));
            for (a, b) in out.chunks_exact(d).zip(mlp.chunks_exact(c.mlp)) {
                both.extend_from_slice(a);
                both.extend_from_slice(b);
            }
            let y = self.mul(&both, n, &format!("{p}.linear2.weight"))?;
            add_gated(&mut x, &y, &gate);
        }

        stop(cancel)?;
        let last = self.mul(&act, 1, "final_layer.adaLN_modulation.1.weight")?;
        let (a, b) = last.split_at(d);
        let (shift, scale) = if plant(2) { (b, a) } else { (a, b) };
        let normed = modulated_norm(&x[n_txt * d..], d, shift, scale);
        self.mul(&normed, n_img, "final_layer.linear.weight")
    }
}
