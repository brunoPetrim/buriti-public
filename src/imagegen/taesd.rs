//! TAESD (`AutoencoderTiny`, madebyollin/taesd, MIT), the tiny VAE DECODER that SDXS-512 uses instead of the 49.5 M parameter
//! `AutoencoderKL` decoder: latent `[1,4,h,w]` -> RGB image `8h x 8w`, 2.4 M parameters in all (the decoder alone is about 1.2 M).
//!
//! The graph is the one of diffusers' `DecoderTiny` (read in `diffusers v0.31.0 src/diffusers/models/autoencoders/vae.py` and
//! `unets/unet_2d_blocks.py` over HTTP; `AutoencoderTinyBlock` there), written out here with the tensor names the SDXS repository
//! stores (`decoder.layers.N.*`, N counts every element of the `nn.Sequential`, ReLUs and upsamples included):
//!
//! ```text
//! x = 3 * tanh(x / 3)                       # the "clamp" of the latent to about [-3, 3] (latent_magnitude = 3)
//! layers.0   conv3x3  4 -> 64  (bias)       layers.1  ReLU
//! for group g in 0..4, with [3,3,3,1] blocks:
//!     block:  y = conv(relu(conv(relu(conv(x)))))     # three 3x3 convs, 64 -> 64, with bias; names `layers.N.conv.{0,2,4}`
//!             x = relu(y + x)                         # the skip is the identity (64 -> 64)
//!     if g < 3:  nearest 2x upsample
//!     conv3x3 64 -> 64 without bias (g < 3) or 64 -> 3 with bias (g = 3)
//! image = 2 * x - 1                         # [0,1] -> [-1,1], the diffusers convention
//! ```
//!
//! The pipeline then does what it does for every SD decoder: `x/2 + 0.5`, clamp to [0,1], round to 8 bits (here that is just
//! `clamp(x_raw, 0, 1)`). The latent scaling factor of TAESD is 1.0 (`vae_config.json`), so SDXS's UNet output goes into the decoder
//! unchanged (the SD-Turbo VAE would divide by 0.18215). Everything else (ReLU, the three upsamples, 8x total) comes from
//! `vae_config.json`: `act_fn relu`, `num_decoder_blocks [3,3,3,1]`, `decoder_block_out_channels [64,64,64,64]`,
//! `upsampling_scaling_factor 2`, `latent_magnitude 3`.
//!
//! Memory at 512 x 512: every activation is `[1,64,512,512]` = 64 MiB; a block holds about three of them.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use super::ops::{self, Tensor};
use super::vae::RgbImage;
use super::weights::{WTensor, Weights};

/// Test-only planted defects (`BURITI_PLANT_IG5=<n>`): 1 the latent clamp is skipped, 2 the residual skip of a block is missing,
/// 3 the upsample is shifted by one pixel, 4 the ReLU after the residual sum of a block is missing, 5 the output is not mapped to
/// [-1,1], 6 the ReLU after the first convolution is missing, 7 the scaling factor is not applied, 8 the wrong clamp scale (tanh(x)
/// instead of 3 tanh(x/3)). Never true outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_IG5").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// What `vae_config.json` of an `AutoencoderTiny` says about the decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct TaesdConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    /// width of every layer (diffusers builds blocks of `block_out_channels[i]` and the convolution after a group keeps that width,
    /// so only one width works; the config is refused when the list is not constant)
    pub channels: usize,
    /// blocks per group; each group but the last ends with a 2x upsample
    pub blocks: Vec<usize>,
    pub latent_magnitude: f32,
    pub scaling: f32,
}

impl TaesdConfig {
    /// SDXS-512-DreamShaper's `vae/config.json` (SPEC C.7).
    pub fn sdxs() -> TaesdConfig {
        TaesdConfig { in_channels: 4, out_channels: 3, channels: 64, blocks: vec![3, 3, 3, 1], latent_magnitude: 3.0, scaling: 1.0 }
    }

    /// Reads a diffusers `vae/config.json` of class `AutoencoderTiny`. What this decoder does not have is an error.
    pub fn from_json(text: &str) -> Result<TaesdConfig, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("vae config is not valid JSON: {e}"))?;
        match v.get("_class_name").and_then(|x| x.as_str()) {
            Some("AutoencoderTiny") => {}
            Some(other) => return Err(format!("vae config: class {other:?} is not the tiny decoder")),
            None => return Err("vae config: no _class_name".into()),
        }
        if let Some(a) = v.get("act_fn").and_then(|x| x.as_str()) {
            if a != "relu" {
                return Err(format!("vae config: activation {a:?} is not supported (only relu)"));
            }
        }
        if let Some(u) = v.get("upsample_fn").and_then(|x| x.as_str()) {
            if u != "nearest" {
                return Err(format!("vae config: upsampling {u:?} is not supported (only nearest)"));
            }
        }
        if v.get("upsampling_scaling_factor").and_then(|x| x.as_u64()).unwrap_or(2) != 2 {
            return Err("vae config: only an upsampling factor of 2 is supported".into());
        }
        let list = |k: &str| -> Result<Vec<usize>, String> {
            v.get(k)
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("vae config: missing list {k}"))?
                .iter()
                .map(|e| e.as_u64().map(|n| n as usize).ok_or_else(|| format!("vae config: {k} must hold integers")))
                .collect()
        };
        let blocks = list("num_decoder_blocks")?;
        let chans = match v.get("decoder_block_out_channels") {
            Some(_) => list("decoder_block_out_channels")?,
            None => list("block_out_channels")?,
        };
        if blocks.is_empty() || blocks.len() != chans.len() {
            return Err("vae config: the decoder block lists do not match".into());
        }
        if chans.iter().any(|&c| c != chans[0]) || chans[0] == 0 {
            return Err("vae config: the decoder widths must all be equal".into());
        }
        let f = |k: &str, d: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(d) as f32;
        let uint = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map(|n| n as usize).unwrap_or(d);
        let cfg = TaesdConfig {
            in_channels: uint("latent_channels", 4),
            out_channels: uint("out_channels", 3),
            channels: chans[0],
            blocks,
            latent_magnitude: f("latent_magnitude", 3.0),
            scaling: f("scaling_factor", 1.0),
        };
        if cfg.latent_magnitude <= 0.0 || cfg.scaling <= 0.0 || cfg.in_channels == 0 || cfg.out_channels == 0 {
            return Err("vae config: a size or scale is not positive".into());
        }
        Ok(cfg)
    }

    /// The decoder multiplies the picture side by this (2 per group but the last).
    pub fn upscale(&self) -> usize {
        1 << (self.blocks.len() - 1)
    }
}

struct Conv<'w> {
    w: WTensor<'w>,
    b: Option<WTensor<'w>>,
}

struct Block<'w> {
    c0: Conv<'w>,
    c2: Conv<'w>,
    c4: Conv<'w>,
}

enum Layer<'w> {
    Conv(Conv<'w>),
    Relu,
    Block(Block<'w>),
    Up,
}

pub struct Taesd<'w> {
    cfg: TaesdConfig,
    layers: Vec<Layer<'w>>,
}

fn conv_of<'w>(w: &'w Weights, base: &str, cin: usize, cout: usize, bias: bool) -> Result<Conv<'w>, String> {
    let wt = w.get(&format!("{base}.weight"))?;
    if wt.shape != [cout, cin, 3, 3] {
        return Err(format!("tensor {base}.weight has shape {:?}, expected {:?}", wt.shape, [cout, cin, 3, 3]));
    }
    let b = if bias {
        let b = w.get(&format!("{base}.bias"))?;
        if b.shape != [cout] {
            return Err(format!("tensor {base}.bias has shape {:?}, expected {:?}", b.shape, [cout]));
        }
        Some(b)
    } else {
        None
    };
    Ok(Conv { w: wt, b })
}

/// `true` for the file of an `AutoencoderTiny` (diffusers names: `decoder.layers.0.weight`), as opposed to an `AutoencoderKL`.
pub fn is_taesd(w: &Weights) -> bool {
    w.has("decoder.layers.0.weight") && !w.has("decoder.conv_in.weight")
}

impl<'w> Taesd<'w> {
    /// Checks that every tensor exists with the right shape (the first missing one is named), so `decode` cannot fail halfway.
    pub fn load(w: &'w Weights, cfg: TaesdConfig) -> Result<Taesd<'w>, String> {
        let c = cfg.channels;
        let mut layers = vec![];
        let mut idx = 0usize;
        layers.push(Layer::Conv(conv_of(w, &format!("decoder.layers.{idx}"), cfg.in_channels, c, true)?));
        idx += 1;
        layers.push(Layer::Relu);
        idx += 1;
        let n = cfg.blocks.len();
        for (g, &nb) in cfg.blocks.iter().enumerate() {
            for _ in 0..nb {
                let base = format!("decoder.layers.{idx}.conv");
                layers.push(Layer::Block(Block {
                    c0: conv_of(w, &format!("{base}.0"), c, c, true)?,
                    c2: conv_of(w, &format!("{base}.2"), c, c, true)?,
                    c4: conv_of(w, &format!("{base}.4"), c, c, true)?,
                }));
                idx += 1;
            }
            let last = g + 1 == n;
            if !last {
                layers.push(Layer::Up);
                idx += 1;
            }
            let (cout, bias) = if last { (cfg.out_channels, true) } else { (c, false) };
            layers.push(Layer::Conv(conv_of(w, &format!("decoder.layers.{idx}"), c, cout, bias)?));
            idx += 1;
        }
        Ok(Taesd { cfg, layers })
    }

    pub fn config(&self) -> &TaesdConfig {
        &self.cfg
    }

    /// Number of progress ticks of one decode.
    fn steps(&self) -> usize {
        self.layers.len() + 1
    }

    fn conv(&self, x: &Tensor, c: &Conv) -> Result<Tensor, String> {
        ops::conv2d(x, &c.w, c.b.as_ref(), 1, 1)
    }

    /// Decodes `latent [1,4,h,w]` (the sampler output) to `[1,3,8h,8w]` in the diffusers convention, [-1,1]-ish, before the 8-bit
    /// conversion. `progress` gets 0..1; `cancel` is checked after every layer.
    pub fn decode_tensor(&self, latent: &Tensor, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<Tensor, String> {
        if latent.shape.len() != 4 || latent.shape[0] != 1 || latent.shape[1] != self.cfg.in_channels {
            return Err(format!("the tiny decoder takes one latent [1,{},h,w] at a time, got {:?}", self.cfg.in_channels, latent.shape));
        }
        let steps = self.steps() as f32;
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
        if !plant(7) {
            let inv = 1.0 / self.cfg.scaling;
            x.data.iter_mut().for_each(|v| *v *= inv);
        }
        clamp_latent(&mut x, self.cfg.latent_magnitude);
        tick("clamp")?;
        let mut first_relu = true;
        for l in &self.layers {
            match l {
                Layer::Conv(c) => {
                    x = self.conv(&x, c)?;
                    tick("convolution")?;
                }
                Layer::Relu => {
                    // the very first ReLU follows the input convolution
                    if !(first_relu && plant(6)) {
                        relu_inplace(&mut x);
                    }
                    first_relu = false;
                    tick("relu")?;
                }
                Layer::Block(b) => {
                    let mut y = self.conv(&x, &b.c0)?;
                    relu_inplace(&mut y);
                    let mut y2 = self.conv(&y, &b.c2)?;
                    drop(y);
                    relu_inplace(&mut y2);
                    let mut y3 = self.conv(&y2, &b.c4)?;
                    drop(y2);
                    if !plant(2) {
                        ops::add_inplace(&mut y3, &x)?;
                    }
                    if !plant(4) {
                        relu_inplace(&mut y3);
                    }
                    x = y3;
                    tick("block")?;
                }
                Layer::Up => {
                    let mut y = ops::upsample_nearest_2x(&x)?;
                    if plant(3) {
                        shift_columns(&mut y);
                    }
                    x = y;
                    tick("upsample")?;
                }
            }
        }
        if !plant(5) {
            x.data.iter_mut().for_each(|v| *v = *v * 2.0 - 1.0);
        }
        Ok(x)
    }

    pub fn decode(&self, latent: &Tensor, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<RgbImage, String> {
        let t = self.decode_tensor(latent, progress, cancel)?;
        Ok(to_rgb(&t))
    }
}

/// `3 * tanh(x / 3)` (the TAESD "clamp"), with `magnitude` in place of 3.
fn clamp_latent(x: &mut Tensor, magnitude: f32) {
    if plant(1) {
        return;
    }
    if plant(8) {
        x.data.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v = v.tanh()));
        return;
    }
    x.data.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v = (*v / magnitude).tanh() * magnitude));
}

fn relu_inplace(x: &mut Tensor) {
    x.data.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v = v.max(0.0)));
}

/// Planted defect only: every row moved one pixel to the right.
fn shift_columns(x: &mut Tensor) {
    let w = x.shape[3];
    for row in x.data.chunks_mut(w) {
        row.rotate_right(1);
    }
}

/// `x/2 + 0.5` (undoing the `2x - 1`), clamp to [0,1], round to 8 bits, planar -> interleaved. Same rule as the full VAE.
pub(crate) fn to_rgb(t: &Tensor) -> RgbImage {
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

/// Opens `vae.safetensors` of a folder and decodes (the pipeline's call).
pub fn decode_file(path: &Path, cfg: TaesdConfig, latent: &Tensor, progress: &dyn Fn(f32), cancel: &AtomicBool) -> Result<RgbImage, String> {
    let w = Weights::open(path)?;
    let t = Taesd::load(&w, cfg)?;
    t.decode(latent, progress, cancel)
}

#[cfg(test)]
#[path = "taesd_tests.rs"]
mod tests;
