//! FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0) in the own image engine (ROADMAP item 35): prompt -> Qwen3-4B hidden states
//! (`native::hidden_tap`) -> Philox noise -> flow-matching Euler steps of the diffusion transformer (`dit.rs`, quantized GGUF) ->
//! the FLUX.2 picture decoder (the block graph of `vae.rs` with 32 latent channels, after the batch statistics and the 2 x 2
//! unfolding of `sampler.rs`). Distilled: no guidance, no negative prompt, 4 steps. Each part is loaded for its stage and freed
//! before the next one.
//!
//! Folder (flat, as the catalog downloads it): `flux2-dit.gguf` (the marker of this family), `text_encoder.gguf`,
//! `vae.safetensors`, `vae_config.json`.
//!
//! EXPERIMENTAL: tested with small synthetic models only; never run on the real weights and never compared with a reference
//! picture. The noise is the engine's Philox generator, so a seed does not give the picture of another program.
//!
//! Planted bugs (tests only): `BURITI_PLANT_A26_FLUX=<n>`, 1 to 15 (`sampler.rs`, `dit.rs`, `native/hidden_tap.rs`).

pub mod dit;
pub mod sampler;

#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::noise::Philox;
use super::ops::Tensor;
use super::pipeline::{peak_resident_bytes, Report};
use super::vae::{Vae, VaeConfig};
use super::weights::Weights;
use super::{GenRequest, GenResult, Progress};
use crate::videogen::wan_weights::WanGguf;

pub const DIT_FILE: &str = "flux2-dit.gguf";
pub const TEXT_FILE: &str = "text_encoder.gguf";
const VAE_FILE: &str = "vae.safetensors";
/// Latent sides above this are decoded in overlapping tiles (less memory; small differences near the borders).
const VAE_TILE_ABOVE: usize = 96;
const VAE_TILE: usize = 64;
const VAE_OVERLAP: usize = 16;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A26_FLUX").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// What the text encoder must give: 512 positions, the hidden states after 9, 18 and 27 layers.
pub struct TextSpec {
    pub positions: usize,
    pub after: &'static [usize],
}

pub const KLEIN_TEXT: TextSpec = TextSpec { positions: 512, after: &[9, 18, 27] };

/// Is this model folder a FLUX.2 klein one? Told by the file names, never by the folder name.
pub fn is_flux2(dir: &Path) -> bool {
    dir.join(DIT_FILE).is_file()
}

pub(crate) fn run(dir: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<(GenResult, Report), String> {
    run_with(dir, req, cancel, progress, &KLEIN_TEXT)
}

fn need(dir: &Path, name: &str) -> Result<std::path::PathBuf, String> {
    let p = dir.join(name);
    if p.is_file() {
        Ok(p)
    } else {
        Err(format!("the model folder has no {name}"))
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::SeqCst) {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

/// `batch_norm_eps` of `vae_config.json` (1e-4 when the folder has no config).
fn norm_eps(dir: &Path) -> Result<f32, String> {
    let p = dir.join("vae_config.json");
    if !p.is_file() {
        return Ok(1e-4);
    }
    let text = std::fs::read_to_string(&p).map_err(|e| format!("cannot read vae_config.json: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("vae config is not valid JSON: {e}"))?;
    Ok(v.get("batch_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-4) as f32)
}

pub(crate) fn run_with(dir: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress), text: &TextSpec) -> Result<(GenResult, Report), String> {
    check_cancel(cancel)?;
    if req.width % 16 != 0 || req.height % 16 != 0 {
        return Err("the picture width and height must be multiples of 16".into());
    }
    let t_all = Instant::now();
    let mut rep = Report::default();
    let dit_file = need(dir, DIT_FILE)?;
    let te_file = need(dir, TEXT_FILE)?;
    let vae_file = need(dir, VAE_FILE)?;
    let eps = norm_eps(dir)?;

    // ---- text ----
    progress(Progress { stage: "text", step: 0, steps: 1 });
    let t0 = Instant::now();
    // the model is dropped inside
    let (ctx, ctx_dim) = crate::native::hidden_tap::text_features(&te_file, &req.prompt, text.positions, text.after, cancel)?;
    rep.text_s = t0.elapsed().as_secs_f64();
    progress(Progress { stage: "text", step: 1, steps: 1 });
    check_cancel(cancel)?;

    // ---- the transformer ----
    let t1 = Instant::now();
    // one image token covers 16 x 16 pixels (the decoder's factor 8, times the 2 x 2 patch)
    let (rows, cols) = ((req.height / 16) as usize, (req.width / 16) as usize);
    let (x, channels) = {
        let loading = super::loadclock::span();
        let gguf = WanGguf::open(&dit_file)?;
        let model = dit::Dit::new(gguf.store())?;
        drop(loading);
        let c = model.cfg;
        if c.text_dim != ctx_dim {
            return Err(format!("the text encoder gives {ctx_dim} features but the image transformer takes {}", c.text_dim));
        }
        let noise = Philox::new(req.seed).randn(c.in_channels * rows * cols);
        let mut x = sampler::pack(&noise, c.in_channels, rows, cols);
        let steps = req.steps as usize;
        let sigmas = sampler::sigmas(steps, rows * cols);
        for k in 0..steps {
            check_cancel(cancel)?;
            progress(Progress { stage: "unet", step: k as u32, steps: req.steps });
            let ts = Instant::now();
            let v = model.forward(&x, &ctx, rows, cols, sigmas[k] * 1000.0, cancel, &|_| {})?;
            let dt = (sigmas[k + 1] - sigmas[k]) as f32;
            for (a, b) in x.iter_mut().zip(&v) {
                *a += dt * b;
            }
            rep.unet_step_s.push(ts.elapsed().as_secs_f64());
        }
        progress(Progress { stage: "unet", step: req.steps, steps: req.steps });
        (x, c.in_channels)
        // the transformer file is unmapped here
    };
    drop(ctx);
    rep.unet_s = t1.elapsed().as_secs_f64();
    check_cancel(cancel)?;

    // ---- picture decoder ----
    progress(Progress { stage: "vae", step: 0, steps: 1 });
    let t2 = Instant::now();
    let img = {
        let loading = super::loadclock::span();
        let w = Weights::open(&vae_file)?;
        let mean = w.get("bn.running_mean")?.to_f32();
        let var = w.get("bn.running_var")?.to_f32();
        if mean.len() != channels {
            return Err("the picture decoder does not fit the image transformer".into());
        }
        let data = sampler::unpack(&x, &mean, &var, eps, rows, cols)?;
        let latent = Tensor::new(vec![1, channels / 4, 2 * rows, 2 * cols], data)?;
        let vae = Vae::load_config(&w, VaeConfig { scaling: 1.0, ..Default::default() })?;
        drop(loading);
        let picture = if (2 * rows).max(2 * cols) > VAE_TILE_ABOVE {
            vae.decode_tiled(&latent, VAE_TILE, VAE_OVERLAP, &|_| {}, cancel)?
        } else {
            vae.decode(&latent, &|_| {}, cancel)?
        };
        picture
    };
    rep.vae_s = t2.elapsed().as_secs_f64();
    progress(Progress { stage: "vae", step: 1, steps: 1 });
    if img.width != req.width as usize || img.height != req.height as usize || img.rgb.len() != img.width * img.height * 3 {
        return Err("the decoded picture has an unexpected size".into());
    }
    rep.total_s = t_all.elapsed().as_secs_f64();
    rep.peak_mb = peak_resident_bytes() as f64 / 1048576.0;
    Ok((GenResult { rgb: img.rgb, width: req.width, height: req.height }, rep))
}
