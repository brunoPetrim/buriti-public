//! AutoencoderKL decoder (Stable Diffusion family): latent `[1,4,h,w]` -> RGB image `8h x 8w`.
//!
//! Graph (diffusers names; the original CompVis names are accepted too, see `Style`): divide by the scaling factor,
//! `post_quant_conv` (1x1), `conv_in`, mid block (resnet, single-head attention, resnet), the up blocks (each: resnets, then a
//! nearest 2x upsample plus a 3x3 convolution except in the last one), GroupNorm + SiLU, `conv_out`, then `x/2 + 0.5`
//! clamped to `[0,1]` and quantised to 8 bits. All GroupNorms use 32 groups and eps 1e-6.
//!
//! Memory: the largest activation is `[1, 256, 8h, 8w]` after the last upsample (268 MB at 512x512); a resnet holds
//! about two to three of those at once. `decode_tiled` trades that for several smaller decodes blended at the borders.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use super::ops::{self, Tensor};
use super::weights::{WTensor, Weights};

/// SD 1.x / 2.x / SD-Turbo latent scaling factor.
pub const SCALING_FACTOR: f32 = 0.18215;

#[derive(Clone, Debug)]
pub struct VaeConfig {
    pub groups: usize,
    pub eps: f32,
    pub scaling: f32,
}

impl Default for VaeConfig {
    fn default() -> Self {
        VaeConfig { groups: 32, eps: 1e-6, scaling: SCALING_FACTOR }
    }
}

pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// RGB8, row-major, 3 bytes per pixel.
    pub rgb: Vec<u8>,
}

impl RgbImage {
    pub fn write_png(&self, path: &Path) -> Result<(), String> {
        let f = std::fs::File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), self.width as u32, self.height as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().map_err(|e| format!("png: {e}"))?;
        wr.write_image_data(&self.rgb).map_err(|e| format!("png: {e}"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Style {
    Diffusers,
    CompVis,
}

struct Conv<'w> {
    w: WTensor<'w>,
    b: Option<WTensor<'w>>,
}

struct Norm<'w> {
    g: WTensor<'w>,
    b: WTensor<'w>,
}

struct Resnet<'w> {
    n1: Norm<'w>,
    c1: Conv<'w>,
    n2: Norm<'w>,
    c2: Conv<'w>,
    short: Option<Conv<'w>>,
}

struct Attn<'w> {
    norm: Norm<'w>,
    q: Conv<'w>,
    k: Conv<'w>,
    v: Conv<'w>,
    o: Conv<'w>,
}

struct UpBlock<'w> {
    resnets: Vec<Resnet<'w>>,
    up: Option<Conv<'w>>,
}

pub struct Vae<'w> {
    cfg: VaeConfig,
    post_quant: Option<Conv<'w>>,
    conv_in: Conv<'w>,
    mid1: Resnet<'w>,
    attn: Attn<'w>,
    mid2: Resnet<'w>,
    ups: Vec<UpBlock<'w>>,
    norm_out: Norm<'w>,
    conv_out: Conv<'w>,
}

struct Finder<'w> {
    w: &'w Weights,
    prefix: String,
}

impl<'w> Finder<'w> {
    fn tensor(&self, name: &str) -> Result<WTensor<'w>, String> {
        self.w.get(&format!("{}{}", self.prefix, name))
    }
    fn has(&self, name: &str) -> bool {
        self.w.has(&format!("{}{}", self.prefix, name))
    }
    /// The first of several candidate bases whose `.weight` exists.
    fn base(&self, cands: &[String]) -> Result<String, String> {
        cands
            .iter()
            .find(|c| self.has(&format!("{c}.weight")))
            .cloned()
            .ok_or_else(|| format!("missing VAE weight {}.weight", cands.first().map(String::as_str).unwrap_or("?")))
    }
    fn conv(&self, cands: &[String]) -> Result<Conv<'w>, String> {
        let base = self.base(cands)?;
        let w = self.tensor(&format!("{base}.weight"))?;
        let b = if self.has(&format!("{base}.bias")) { Some(self.tensor(&format!("{base}.bias"))?) } else { None };
        Ok(Conv { w, b })
    }
    fn norm(&self, cands: &[String]) -> Result<Norm<'w>, String> {
        let base = self.base(cands)?;
        Ok(Norm { g: self.tensor(&format!("{base}.weight"))?, b: self.tensor(&format!("{base}.bias"))? })
    }
    fn resnet(&self, base: &str) -> Result<Resnet<'w>, String> {
        let s = |x: &str| vec![format!("{base}.{x}")];
        let short = if self.has(&format!("{base}.conv_shortcut.weight")) || self.has(&format!("{base}.nin_shortcut.weight")) {
            Some(self.conv(&[format!("{base}.conv_shortcut"), format!("{base}.nin_shortcut")])?)
        } else {
            None
        };
        Ok(Resnet { n1: self.norm(&s("norm1"))?, c1: self.conv(&s("conv1"))?, n2: self.norm(&s("norm2"))?, c2: self.conv(&s("conv2"))?, short })
    }
}

impl<'w> Vae<'w> {
    /// Standard SD VAE decoder (32 groups, eps 1e-6, scaling 0.18215); the block layout is read from the tensors.
    pub fn load(w: &'w Weights) -> Result<Vae<'w>, String> {
        Vae::load_config(w, VaeConfig::default())
    }

    pub fn load_config(w: &'w Weights, cfg: VaeConfig) -> Result<Vae<'w>, String> {
        let prefix = ["", "first_stage_model.", "vae."]
            .iter()
            .find(|p| w.has(&format!("{p}decoder.conv_in.weight")))
            .ok_or("this file has no VAE decoder (decoder.conv_in.weight is missing)")?
            .to_string();
        let f = Finder { w, prefix };
        let style = if f.has("decoder.mid.block_1.conv1.weight") { Style::CompVis } else { Style::Diffusers };
        let one = |s: &str| vec![s.to_string()];
        // the quantisation convolution of the decoder side is optional in some exports
        let post_quant = if f.has("post_quant_conv.weight") { Some(f.conv(&one("post_quant_conv"))?) } else { None };
        let conv_in = f.conv(&one("decoder.conv_in"))?;
        let (m1, ma, m2) = match style {
            Style::Diffusers => ("decoder.mid_block.resnets.0", "decoder.mid_block.attentions.0", "decoder.mid_block.resnets.1"),
            Style::CompVis => ("decoder.mid.block_1", "decoder.mid.attn_1", "decoder.mid.block_2"),
        };
        let mid1 = f.resnet(m1)?;
        let mid2 = f.resnet(m2)?;
        let attn = {
            let nm = f.norm(&[format!("{ma}.group_norm"), format!("{ma}.norm")])?;
            let c = |names: &[&str]| f.conv(&names.iter().map(|n| format!("{ma}.{n}")).collect::<Vec<_>>());
            Attn { norm: nm, q: c(&["to_q", "query", "q"])?, k: c(&["to_k", "key", "k"])?, v: c(&["to_v", "value", "v"])?, o: c(&["to_out.0", "proj_attn", "proj_out"])? }
        };
        // number of up blocks and resnets per block
        let mut levels = 0;
        while match style {
            Style::Diffusers => f.has(&format!("decoder.up_blocks.{levels}.resnets.0.conv1.weight")),
            Style::CompVis => f.has(&format!("decoder.up.{levels}.block.0.conv1.weight")),
        } {
            levels += 1;
        }
        if levels == 0 {
            return Err("the VAE decoder has no up blocks".into());
        }
        let mut ups = Vec::new();
        for i in 0..levels {
            let (rbase, ubase) = match style {
                Style::Diffusers => (format!("decoder.up_blocks.{i}.resnets"), format!("decoder.up_blocks.{i}.upsamplers.0.conv")),
                // CompVis counts the up levels from the highest resolution: level 0 is the LAST block
                Style::CompVis => (format!("decoder.up.{}.block", levels - 1 - i), format!("decoder.up.{}.upsample.conv", levels - 1 - i)),
            };
            let mut resnets = Vec::new();
            while f.has(&format!("{rbase}.{}.conv1.weight", resnets.len())) {
                resnets.push(f.resnet(&format!("{rbase}.{}", resnets.len()))?);
            }
            let up = if f.has(&format!("{ubase}.weight")) { Some(f.conv(&[ubase])?) } else { None };
            ups.push(UpBlock { resnets, up });
        }
        let norm_out = f.norm(&["decoder.conv_norm_out".to_string(), "decoder.norm_out".to_string()])?;
        let conv_out = f.conv(&one("decoder.conv_out"))?;
        Ok(Vae { cfg, post_quant, conv_in, mid1, attn, mid2, ups, norm_out, conv_out })
    }

    fn conv(&self, x: &Tensor, c: &Conv, pad: usize) -> Result<Tensor, String> {
        ops::conv2d(x, &c.w, c.b.as_ref(), 1, pad)
    }

    fn resnet(&self, x: Tensor, r: &Resnet) -> Result<Tensor, String> {
        let groups = if ops::plant(9) { 1 } else { self.cfg.groups };
        let h = ops::group_norm(&x, groups, &r.n1.g, &r.n1.b, self.cfg.eps, true)?;
        let h = self.conv(&h, &r.c1, 1)?;
        let h = ops::group_norm(&h, groups, &r.n2.g, &r.n2.b, self.cfg.eps, true)?;
        let mut h = self.conv(&h, &r.c2, 1)?;
        if ops::plant(7) {
            return Ok(h); // planted: the skip connection is missing
        }
        match &r.short {
            Some(s) => ops::add_inplace(&mut h, &self.conv(&x, s, 0)?)?,
            None => ops::add_inplace(&mut h, &x)?,
        }
        Ok(h)
    }

    /// Single-head self attention over the h*w positions, residual.
    fn attention(&self, x: Tensor) -> Result<Tensor, String> {
        let a = &self.attn;
        let (h, w) = (x.shape[2], x.shape[3]);
        let n = ops::group_norm(&x, self.cfg.groups, &a.norm.g, &a.norm.b, self.cfg.eps, false)?;
        let tok = ops::nchw_to_tokens(&n)?;
        drop(n);
        let lin = |c: &Conv| -> Result<Tensor, String> {
            let w = if c.w.shape.len() == 4 { c.w.reshaped(&[c.w.shape[0], c.w.shape[1]])? } else { c.w.clone() };
            ops::linear(&tok, &w, c.b.as_ref())
        };
        let (q, k, v) = (lin(&a.q)?, lin(&a.k)?, lin(&a.v)?);
        let o = ops::attention(&q, &k, &v, 1, false)?;
        drop((q, k, v));
        let ow = if a.o.w.shape.len() == 4 { a.o.w.reshaped(&[a.o.w.shape[0], a.o.w.shape[1]])? } else { a.o.w.clone() };
        let o = ops::linear(&o, &ow, a.o.b.as_ref())?;
        let o = ops::tokens_to_nchw(&o, h, w)?;
        ops::add(&x, &o)
    }

    /// Decodes `latent [1,4,h,w]` (the sampler output, still multiplied by the scaling factor) to an RGB image `8h x 8w`.
    /// `progress` gets 0..1; `cancel` is checked between blocks.
    pub fn decode(&self, latent: &Tensor, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<RgbImage, String> {
        let t = self.decode_tensor(latent, progress, cancel)?;
        Ok(to_rgb(&t))
    }

    /// The decoded image as floats in [-1, 1]-ish (before `x/2 + 0.5`): `[1,3,8h,8w]`.
    pub fn decode_tensor(&self, latent: &Tensor, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<Tensor, String> {
        if latent.shape.len() != 4 || latent.shape[0] != 1 {
            return Err(format!("the VAE decodes one latent [1,c,h,w] at a time, got {:?}", latent.shape));
        }
        let steps = (5 + self.ups.iter().map(|u| u.resnets.len() + usize::from(u.up.is_some())).sum::<usize>()) as f32;
        let mut done = 0f32;
        let mut tick = |what: &str| -> Result<(), String> {
            if cancel.load(Ordering::Relaxed) {
                return Err(format!("cancelled during the VAE decode ({what})"));
            }
            done += 1.0;
            progress((done / steps).min(1.0));
            Ok(())
        };
        let mut x = latent.clone();
        if !ops::plant(8) {
            let inv = 1.0 / self.cfg.scaling;
            x.data.iter_mut().for_each(|v| *v *= inv);
        }
        if let Some(pq) = &self.post_quant {
            x = self.conv(&x, pq, 0)?;
        }
        x = self.conv(&x, &self.conv_in, 1)?;
        tick("conv_in")?;
        x = self.resnet(x, &self.mid1)?;
        tick("mid resnet")?;
        x = self.attention(x)?;
        tick("mid attention")?;
        x = self.resnet(x, &self.mid2)?;
        tick("mid resnet")?;
        for u in &self.ups {
            for r in &u.resnets {
                x = self.resnet(x, r)?;
                tick("up resnet")?;
            }
            if let Some(up) = &u.up {
                let y = ops::upsample_nearest_2x(&x)?;
                drop(x);
                x = self.conv(&y, up, 1)?;
                tick("upsample")?;
            }
        }
        ops::group_norm_inplace(&mut x, self.cfg.groups, &self.norm_out.g, &self.norm_out.b, self.cfg.eps, true)?;
        let x = self.conv(&x, &self.conv_out, 1)?;
        tick("conv_out")?;
        Ok(x)
    }

    /// Tiled decode: the latent is cut into overlapping tiles of `tile` x `tile` (latent pixels, `overlap` shared),
    /// each decoded alone, and the borders are blended with a linear ramp. Lower peak memory; the result differs from
    /// `decode` near the tile borders (the attention and the GroupNorm statistics only see one tile).
    pub fn decode_tiled(&self, latent: &Tensor, tile: usize, overlap: usize, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<RgbImage, String> {
        if latent.shape.len() != 4 || latent.shape[0] != 1 {
            return Err(format!("the VAE decodes one latent [1,c,h,w] at a time, got {:?}", latent.shape));
        }
        let (c, h, w) = (latent.shape[1], latent.shape[2], latent.shape[3]);
        if tile == 0 || overlap >= tile {
            return Err("tile must be larger than the overlap".into());
        }
        if h <= tile && w <= tile {
            return self.decode(latent, progress, cancel);
        }
        let step = tile - overlap;
        let starts = |n: usize| -> Vec<usize> {
            let mut v = vec![0];
            while *v.last().unwrap() + tile < n {
                let nx = (*v.last().unwrap() + step).min(n - tile);
                v.push(nx);
            }
            v
        };
        let (ys, xs) = (starts(h), starts(w));
        let sc = 1usize << self.ups.iter().filter(|u| u.up.is_some()).count();
        let (oh, ow) = (h * sc, w * sc);
        let mut acc = vec![0f32; 3 * oh * ow];
        let mut wsum = vec![0f32; oh * ow];
        let total = (ys.len() * xs.len()) as f32;
        let mut n = 0f32;
        for &y0 in &ys {
            for &x0 in &xs {
                let th = tile.min(h - y0);
                let tw = tile.min(w - x0);
                let mut sub = Tensor::zeros(&[1, c, th, tw]);
                for ci in 0..c {
                    for yy in 0..th {
                        let src = &latent.data[(ci * h + y0 + yy) * w + x0..(ci * h + y0 + yy) * w + x0 + tw];
                        sub.data[(ci * th + yy) * tw..(ci * th + yy + 1) * tw].copy_from_slice(src);
                    }
                }
                let base = n;
                let dec = self.decode_tensor(&sub, &|p| progress((base + p) / total), cancel)?;
                n += 1.0;
                let (dh, dw) = (th * sc, tw * sc);
                // ramp weights: 0 at a border shared with a neighbour tile, rising to 1 across the overlap
                let ramp = |i: usize, len: usize, first: bool, last: bool| -> f32 {
                    let o = (overlap * sc).max(1) as f32;
                    let mut f = 1f32;
                    if !first {
                        f = f.min((i as f32 + 0.5) / o);
                    }
                    if !last {
                        f = f.min(((len - i) as f32 - 0.5) / o);
                    }
                    f.clamp(0.0, 1.0).max(1e-4)
                };
                let (fy, ly) = (y0 == 0, y0 + th >= h);
                let (fx, lx) = (x0 == 0, x0 + tw >= w);
                for yy in 0..dh {
                    let wy = ramp(yy, dh, fy, ly);
                    for xx in 0..dw {
                        let wgt = wy * ramp(xx, dw, fx, lx);
                        let o = (y0 * sc + yy) * ow + x0 * sc + xx;
                        wsum[o] += wgt;
                        for ch in 0..3 {
                            acc[ch * oh * ow + o] += wgt * dec.data[(ch * dh + yy) * dw + xx];
                        }
                    }
                }
            }
        }
        for ch in 0..3 {
            for o in 0..oh * ow {
                acc[ch * oh * ow + o] /= wsum[o];
            }
        }
        Ok(to_rgb(&Tensor { shape: vec![1, 3, oh, ow], data: acc }))
    }
}

/// `x/2 + 0.5`, clamp to [0,1], round to 8 bits, planar -> interleaved.
fn to_rgb(t: &Tensor) -> RgbImage {
    let (c, h, w) = (t.shape[1], t.shape[2], t.shape[3]);
    let mut rgb = vec![0u8; h * w * 3];
    for p in 0..h * w {
        for ch in 0..3.min(c) {
            let v = (t.data[ch * h * w + p] * 0.5 + 0.5).clamp(0.0, 1.0);
            rgb[p * 3 + ch] = (v * 255.0 + 0.5) as u8;
        }
    }
    RgbImage { width: w, height: h, rgb }
}

#[cfg(test)]
#[path = "vae_tests.rs"]
mod tests;
