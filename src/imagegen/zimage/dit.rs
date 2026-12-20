//! Z-Image "single stream" DiT (diffusers `ZImageTransformer2DModel`), read from a GGUF file with the ComfyUI / "lumina2" tensor
//! names (`x_embedder`, `noise_refiner`, `context_refiner`, `layers`, `attention.qkv` = q, k, v concatenated, `final_layer`).
//! The matrix products are the native engine's (`matmat_mm`): Q4_K / Q8_0 weights with int8 activations, F32 weights in float.
//!
//! Forward: the latent is cut into 2x2 patches (one token each) and embedded; image and caption tokens are padded to a multiple of
//! 32 (the padding tokens are learned vectors and DO take part in the attention, as in the reference); two refiner blocks run on the
//! image tokens (with the timestep modulation) and two on the caption (without); then the main blocks run on `[image, caption]`
//! and the final layer turns the image tokens back into patches. Positions are 3D (caption index or image time slot, row, column).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::imagegen::ops;
use crate::native::gguf::Gguf;
use crate::native::model::{load_tensor, matmat_mm, Tensor as NTensor};
use crate::native::quant::dequant_row;

use super::plant;

/// Both token sequences are padded to a multiple of this.
pub(crate) const SEQ_MULTI: usize = 32;
/// Tokens per call of the matrix product (cache friendliness only).
const CHUNK: usize = 64;

/// What the tensors cannot tell: the split of a head between the three position axes, and the RoPE base.
#[derive(Clone, Copy, Debug)]
pub struct DitConfig {
    pub axes: [usize; 3],
    pub theta: f64,
}

impl DitConfig {
    /// The published `transformer/config.json` of Z-Image-Turbo.
    pub fn z_image() -> DitConfig {
        DitConfig { axes: [32, 48, 48], theta: 256.0 }
    }
}

struct Lin {
    t: NTensor,
    rows: usize,
    cols: usize,
    bias: Option<Vec<f32>>,
}

impl Lin {
    fn load(g: &Gguf, base: &str, bias: bool) -> Result<Lin, String> {
        let name = format!("{base}.weight");
        let info = g.tensors.get(&name).ok_or_else(|| format!("missing tensor: {name}"))?;
        if info.dims.len() < 2 {
            return Err(format!("tensor {name} is not a matrix"));
        }
        let cols = info.dims[0];
        let rows: usize = info.dims[1..].iter().product();
        if cols == 0 || rows == 0 {
            return Err(format!("tensor {name} is empty"));
        }
        let t = load_tensor(g, &name)?;
        let bias = if bias { Some(vector(g, &format!("{base}.bias"), rows)?) } else { None };
        Ok(Lin { t, rows, cols, bias })
    }

    fn want(self, rows: usize, cols: usize, what: &str) -> Result<Lin, String> {
        if (self.rows, self.cols) != (rows, cols) {
            return Err(format!("this file does not look like a Z-Image DiT: {what} is {}x{}, expected {rows}x{cols}", self.rows, self.cols));
        }
        Ok(self)
    }

    /// `x` = `n` rows of `cols` values; returns `n` rows of `rows` values.
    fn run(&self, mm: &[u8], x: &[f32], n: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), n * self.cols);
        let mut out = vec![0f32; n * self.rows];
        let mut c0 = 0;
        while c0 < n {
            let c1 = (c0 + CHUNK).min(n);
            matmat_mm(mm, &self.t, &x[c0 * self.cols..c1 * self.cols], c1 - c0, self.rows, &mut out[c0 * self.rows..c1 * self.rows]);
            c0 = c1;
        }
        if let Some(b) = &self.bias {
            for row in out.chunks_mut(self.rows) {
                row.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
        }
        out
    }
}

/// A whole tensor as f32 (norm scales, biases, pad tokens), checked to hold `n` values.
fn vector(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor: {name}"))?;
    let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("tensor {name}: quantization type {} is not supported", info.ggml_type))?;
    let count: usize = info.dims.iter().product();
    let (be, bb) = dtype.block();
    if count != n || n % be != 0 {
        return Err(format!("tensor {name} has {count} values, expected {n}"));
    }
    let end = info.offset.checked_add(n / be * bb).ok_or("tensor offset overflows")?;
    let bytes = g.mmap.get(info.offset..end).ok_or_else(|| format!("tensor {name} goes past the end of the file"))?;
    let mut out = vec![0f32; n];
    dequant_row(dtype, bytes, &mut out);
    Ok(out)
}

fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_mut(w.len()) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
        let r = 1.0 / (ms + eps).sqrt();
        row.iter_mut().zip(w).for_each(|(v, w)| *v = *v * r * w);
    }
}

fn layer_norm_plain(x: &mut [f32], d: usize, eps: f32) {
    for row in x.chunks_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let r = 1.0 / (var + eps).sqrt();
        row.iter_mut().for_each(|v| *v = (*v - mean) * r);
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// `[cos(t f_0) .. cos(t f_h), sin(t f_0) .. sin(t f_h)]`, `f_i = 10000^(-i/h)`.
pub(crate) fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    for i in 0..half {
        let f = (-(10000f32.ln()) * i as f32 / half as f32).exp();
        out[i] = (t * f).cos();
        out[half + i] = (t * f).sin();
    }
    out
}

/// cos and sin per position and per complex pair of a head.
pub(crate) fn rope_table(pos: &[[usize; 3]], cfg: &DitConfig) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(pos.len() * cfg.axes.iter().sum::<usize>() / 2);
    for p in pos {
        for (a, &d) in cfg.axes.iter().enumerate() {
            for k in 0..d / 2 {
                let freq = 1.0 / cfg.theta.powf(2.0 * k as f64 / d as f64);
                let angle = (p[a] as f64 * freq) as f32;
                let (s, c) = angle.sin_cos();
                out.push((c, if plant(1) { -s } else { s }));
            }
        }
    }
    out
}

/// Rotates the adjacent pairs of every head of every token. `x`: n rows of `heads * head_dim`.
fn apply_rope(x: &mut [f32], rope: &[(f32, f32)], heads: usize, head_dim: usize) {
    let pairs = head_dim / 2;
    for (t, row) in x.chunks_mut(heads * head_dim).enumerate() {
        let r = &rope[t * pairs..(t + 1) * pairs];
        for head in row.chunks_mut(head_dim) {
            for (v, &(c, s)) in head.chunks_exact_mut(2).zip(r) {
                let (a, b) = (v[0], v[1]);
                v[0] = a * c - b * s;
                v[1] = a * s + b * c;
            }
        }
    }
}

struct Block {
    attn_norm1: Vec<f32>,
    attn_norm2: Vec<f32>,
    ffn_norm1: Vec<f32>,
    ffn_norm2: Vec<f32>,
    qkv: Lin,
    out: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    w1: Lin,
    w2: Lin,
    w3: Lin,
    adaln: Option<Lin>,
}

pub struct Dit<'g> {
    g: &'g Gguf,
    cfg: DitConfig,
    eps: f32,
    dim: usize,
    heads: usize,
    head_dim: usize,
    cap_dim: usize,
    patch_dim: usize,
    cap_norm: Vec<f32>,
    cap_lin: Lin,
    x_embed: Lin,
    x_pad: Vec<f32>,
    cap_pad: Vec<f32>,
    t0: Lin,
    t2: Lin,
    noise_refiner: Vec<Block>,
    context_refiner: Vec<Block>,
    layers: Vec<Block>,
    final_adaln: Lin,
    final_lin: Lin,
}

impl<'g> Dit<'g> {
    pub fn load(g: &'g Gguf, cfg: DitConfig) -> Result<Dit<'g>, String> {
        let x_embed = Lin::load(g, "x_embedder", true)?;
        let (dim, patch_dim) = (x_embed.rows, x_embed.cols);
        let head_dim: usize = cfg.axes.iter().sum();
        if head_dim == 0 || dim % head_dim != 0 || cfg.axes.iter().any(|a| a % 2 != 0) || patch_dim % 4 != 0 {
            return Err("this file does not look like a Z-Image DiT: the width does not fit the position axes".into());
        }
        let heads = dim / head_dim;
        let cap_info = g.tensors.get("cap_embedder.0.weight").ok_or("missing tensor: cap_embedder.0.weight")?;
        let cap_dim: usize = cap_info.dims.iter().product();
        let cap_norm = vector(g, "cap_embedder.0.weight", cap_dim)?;
        let cap_lin = Lin::load(g, "cap_embedder.1", true)?.want(dim, cap_dim, "cap_embedder.1")?;
        let t0 = Lin::load(g, "t_embedder.mlp.0", true)?;
        let t2 = Lin::load(g, "t_embedder.mlp.2", true)?;
        if t2.cols != t0.rows || t0.cols % 2 != 0 {
            return Err("this file does not look like a Z-Image DiT: the timestep embedder does not fit".into());
        }
        let cond = t2.rows;
        let block = |prefix: &str, modulated: bool| -> Result<Block, String> {
            let n = |s: &str| format!("{prefix}.{s}");
            let w1 = Lin::load(g, &n("feed_forward.w1"), false)?;
            let hidden = w1.rows;
            Ok(Block {
                attn_norm1: vector(g, &n("attention_norm1.weight"), dim)?,
                attn_norm2: vector(g, &n("attention_norm2.weight"), dim)?,
                ffn_norm1: vector(g, &n("ffn_norm1.weight"), dim)?,
                ffn_norm2: vector(g, &n("ffn_norm2.weight"), dim)?,
                qkv: Lin::load(g, &n("attention.qkv"), false)?.want(3 * dim, dim, "attention.qkv")?,
                out: Lin::load(g, &n("attention.out"), false)?.want(dim, dim, "attention.out")?,
                q_norm: vector(g, &n("attention.q_norm.weight"), head_dim)?,
                k_norm: vector(g, &n("attention.k_norm.weight"), head_dim)?,
                w1: w1.want(hidden, dim, "feed_forward.w1")?,
                w2: Lin::load(g, &n("feed_forward.w2"), false)?.want(dim, hidden, "feed_forward.w2")?,
                w3: Lin::load(g, &n("feed_forward.w3"), false)?.want(hidden, dim, "feed_forward.w3")?,
                adaln: if modulated { Some(Lin::load(g, &n("adaLN_modulation.0"), true)?.want(4 * dim, cond, "adaLN_modulation")?) } else { None },
            })
        };
        let stack = |name: &str, modulated: bool| -> Result<Vec<Block>, String> {
            let mut v = Vec::new();
            while g.tensors.contains_key(&format!("{name}.{}.attention.qkv.weight", v.len())) {
                v.push(block(&format!("{name}.{}", v.len()), modulated)?);
            }
            if v.is_empty() {
                return Err(format!("this file does not look like a Z-Image DiT: it has no {name} blocks"));
            }
            Ok(v)
        };
        let noise_refiner = stack("noise_refiner", true)?;
        let context_refiner = stack("context_refiner", false)?;
        let layers = stack("layers", true)?;
        Ok(Dit {
            g,
            cfg,
            eps: 1e-5,
            dim,
            heads,
            head_dim,
            cap_dim,
            patch_dim,
            cap_norm,
            cap_lin,
            x_embed,
            x_pad: vector(g, "x_pad_token", dim)?,
            cap_pad: vector(g, "cap_pad_token", dim)?,
            t0,
            t2,
            noise_refiner,
            context_refiner,
            layers,
            final_adaln: Lin::load(g, "final_layer.adaLN_modulation.1", true)?.want(dim, cond, "final_layer.adaLN_modulation")?,
            final_lin: Lin::load(g, "final_layer.linear", true)?.want(patch_dim, dim, "final_layer.linear")?,
        })
    }

    /// Latent channels (16 for the published model).
    pub fn channels(&self) -> usize {
        self.patch_dim / 4
    }

    pub fn cap_dim(&self) -> usize {
        self.cap_dim
    }

    fn block(&self, b: &Block, x: &mut [f32], n: usize, rope: &[(f32, f32)], cond: &[f32]) -> Result<(), String> {
        let (d, mm) = (self.dim, &self.g.mmap[..]);
        // [scale_msa, gate_msa, scale_mlp, gate_mlp]
        let m = b.adaln.as_ref().map(|l| {
            let mut m = l.run(mm, cond, 1);
            let one = if plant(3) { 0.0 } else { 1.0 };
            for (i, v) in m.iter_mut().enumerate() {
                if (i / d) % 2 == 0 {
                    *v += one;
                } else if !plant(2) {
                    *v = v.tanh();
                }
            }
            m
        });
        let part = |i: usize| m.as_ref().map(|m| &m[i * d..(i + 1) * d]);
        let scale = |h: &mut [f32], s: Option<&[f32]>| {
            if let Some(s) = s {
                h.chunks_mut(d).for_each(|r| r.iter_mut().zip(s).for_each(|(v, s)| *v *= s));
            }
        };
        let add_gated = |x: &mut [f32], y: &[f32], g: Option<&[f32]>| {
            for (xr, yr) in x.chunks_mut(d).zip(y.chunks(d)) {
                for i in 0..d {
                    xr[i] += g.map_or(1.0, |g| g[i]) * yr[i];
                }
            }
        };

        let mut h = x.to_vec();
        rms_norm(&mut h, &b.attn_norm1, self.eps);
        scale(&mut h, part(0));
        let qkv = b.qkv.run(mm, &h, n);
        let mut q = Vec::with_capacity(n * d);
        let mut k = Vec::with_capacity(n * d);
        let mut v = Vec::with_capacity(n * d);
        let (qi, vi) = if plant(12) { (2, 0) } else { (0, 2) };
        for row in qkv.chunks(3 * d) {
            q.extend_from_slice(&row[qi * d..(qi + 1) * d]);
            k.extend_from_slice(&row[d..2 * d]);
            v.extend_from_slice(&row[vi * d..(vi + 1) * d]);
        }
        drop(qkv);
        if !plant(4) {
            rms_norm(&mut q, &b.q_norm, self.eps);
            rms_norm(&mut k, &b.k_norm, self.eps);
        }
        apply_rope(&mut q, rope, self.heads, self.head_dim);
        apply_rope(&mut k, rope, self.heads, self.head_dim);
        let q = ops::Tensor::new(vec![1, n, d], q)?;
        let k = ops::Tensor::new(vec![1, n, d], k)?;
        let v = ops::Tensor::new(vec![1, n, d], v)?;
        let att = ops::attention(&q, &k, &v, self.heads, false)?;
        drop((q, k, v));
        let mut o = b.out.run(mm, &att.data, n);
        drop(att);
        rms_norm(&mut o, &b.attn_norm2, self.eps);
        add_gated(x, &o, part(1));

        let mut h = x.to_vec();
        rms_norm(&mut h, &b.ffn_norm1, self.eps);
        scale(&mut h, part(2));
        let mut a = b.w1.run(mm, &h, n);
        let mut c = b.w3.run(mm, &h, n);
        if plant(13) {
            std::mem::swap(&mut a, &mut c);
        }
        a.iter_mut().zip(&c).for_each(|(a, c)| *a = silu(*a) * c);
        drop(c);
        let mut f = b.w2.run(mm, &a, n);
        rms_norm(&mut f, &b.ffn_norm2, self.eps);
        add_gated(x, &f, part(3));
        Ok(())
    }

    /// One evaluation. `latent` = `[channels, h, w]` (h and w even), `cap` = rows of `cap_dim`, `t` = 1 - sigma.
    /// Returns the raw output of the network in the latent layout (the caller negates it to get the velocity).
    pub fn forward(&self, latent: &[f32], h: usize, w: usize, cap: &[f32], t: f32, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let (d, ch, mm) = (self.dim, self.channels(), &self.g.mmap[..]);
        if h == 0 || w == 0 || h % 2 != 0 || w % 2 != 0 || latent.len() != ch * h * w {
            return Err("Z-Image: the latent does not have the expected shape".into());
        }
        if cap.is_empty() || cap.len() % self.cap_dim != 0 {
            return Err("Z-Image: the text encoder width does not match the model".into());
        }
        let check = || if cancel.load(Ordering::SeqCst) { Err("cancelled".to_string()) } else { Ok(()) };
        check()?;
        let pad_to = |n: usize| if plant(18) { n } else { n.div_ceil(SEQ_MULTI) * SEQ_MULTI };
        let pad = |v: &mut Vec<f32>, token: &[f32], total: usize| {
            while v.len() < total * d {
                if plant(5) {
                    v.resize(v.len() + d, 0.0);
                } else {
                    v.extend_from_slice(token);
                }
            }
        };

        // caption
        let n_cap = cap.len() / self.cap_dim;
        let cap_total = pad_to(n_cap);
        let mut c = cap.to_vec();
        if !plant(17) {
            rms_norm(&mut c, &self.cap_norm, self.eps);
        }
        let mut c = self.cap_lin.run(mm, &c, n_cap);
        pad(&mut c, &self.cap_pad, cap_total);
        let cap_pos: Vec<[usize; 3]> = (0..cap_total).map(|i| [1 + i, 0, 0]).collect();

        // image
        let (th, tw) = (h / 2, w / 2);
        let n_img = th * tw;
        let img_total = pad_to(n_img);
        let patches = patchify(latent, ch, h, w);
        let mut x = self.x_embed.run(mm, &patches, n_img);
        pad(&mut x, &self.x_pad, img_total);
        let slot = if plant(6) { cap_total } else { cap_total + 1 };
        let mut img_pos: Vec<[usize; 3]> = (0..n_img).map(|i| [slot, i / tw, i % tw]).collect();
        img_pos.resize(img_total, [0, 0, 0]);

        // timestep condition
        let mut e = self.t0.run(mm, &timestep_embedding(t * 1000.0, self.t0.cols), 1);
        e.iter_mut().for_each(|v| *v = silu(*v));
        let cond = self.t2.run(mm, &e, 1);

        let img_rope = rope_table(&img_pos, &self.cfg);
        let cap_rope = rope_table(&cap_pos, &self.cfg);
        for b in &self.noise_refiner {
            check()?;
            self.block(b, &mut x, img_total, &img_rope, &cond)?;
        }
        for b in &self.context_refiner {
            check()?;
            self.block(b, &mut c, cap_total, &cap_rope, &cond)?;
        }
        x.extend_from_slice(&c);
        drop(c);
        let mut rope = img_rope;
        rope.extend_from_slice(&cap_rope);
        let n = img_total + cap_total;
        for b in &self.layers {
            check()?;
            self.block(b, &mut x, n, &rope, &cond)?;
        }

        // final layer, image tokens only
        let from = if plant(11) { cap_total } else { 0 };
        let mut y = x[from * d..(from + n_img) * d].to_vec();
        layer_norm_plain(&mut y, d, 1e-6);
        let mut s = cond.clone();
        if !plant(14) {
            s.iter_mut().for_each(|v| *v = silu(*v));
        }
        let s = self.final_adaln.run(mm, &s, 1);
        y.chunks_mut(d).for_each(|r| r.iter_mut().zip(&s).for_each(|(v, s)| *v *= 1.0 + s));
        let out = self.final_lin.run(mm, &y, n_img);
        Ok(unpatchify(&out, ch, h, w))
    }
}

/// `[c, h, w]` -> `(h/2)*(w/2)` tokens of `4c` values ordered (row in patch, column in patch, channel).
pub(crate) fn patchify(latent: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * h * w];
    let tw = w / 2;
    for y in 0..h {
        for x in 0..w {
            let (ph, pw) = if plant(7) { (x % 2, y % 2) } else { (y % 2, x % 2) };
            let at = ((y / 2) * tw + x / 2) * 4 * c + (ph * 2 + pw) * c;
            for ci in 0..c {
                out[at + ci] = latent[(ci * h + y) * w + x];
            }
        }
    }
    out
}

pub(crate) fn unpatchify(tokens: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * h * w];
    let tw = w / 2;
    for y in 0..h {
        for x in 0..w {
            let at = ((y / 2) * tw + x / 2) * 4 * c + ((y % 2) * 2 + x % 2) * c;
            for ci in 0..c {
                out[(ci * h + y) * w + x] = tokens[at + ci];
            }
        }
    }
    out
}
