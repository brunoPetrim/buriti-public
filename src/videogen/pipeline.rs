//! The pipeline of video generation: umT5 text encoder -> sampling loop with the DiT (two forwards per step with guidance) -> VAE decode.
//! It is written against three TRAITS (`TextEncoder`, `Denoiser`, `VaeDecoder`) and a `Loader` that opens them one at a time, so it is
//! tested with fakes and the real components (other agents' code) are plugged in by `Loader` after the merge.
//!
//! Memory order (the study, section 4): the text encoder is loaded, run on the prompt (and the negative prompt) and DROPPED before the DiT
//! is loaded; with a starting picture the VAE is loaded to encode it and dropped; the DiT is dropped before the VAE is loaded again to
//! decode. Nothing but the latent (a few MB) and the two text embeddings is alive between the parts.

use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

use super::{
    sampler::{self, LatentDims},
    unipc,
    GenRequest, GenResult, Progress, VideoBackend,
};

/// A prompt after the text encoder: `tokens` rows of `dim` floats (row-major).
#[derive(Clone, Debug, PartialEq)]
pub struct TextEmbedding {
    pub data: Vec<f32>,
    pub tokens: usize,
    pub dim: usize,
}

/// umT5 (agent w1: `encode(prompt) -> hidden`).
pub trait TextEncoder {
    fn encode(&self, prompt: &str, cancel: &AtomicBool) -> Result<TextEmbedding, String>;
}

/// The DiT (agent w3: `forward(...)`). `latent` is `[C][F][H][W]` of `dims`; `frame_t[f]` is the timestep of latent frame `f` (0 on a
/// conditioned first frame, else `t`). Returns the velocity, the same shape as `latent`.
pub trait Denoiser {
    fn forward(&self, latent: &[f32], dims: LatentDims, frame_t: &[f32], text: &TextEmbedding, cancel: &AtomicBool) -> Result<Vec<f32>, String>;
}

/// The VAE (agent w2: `decode(latents) -> frames`). `decode` returns one 8-bit RGB picture (`w * h * 3`) per pixel frame and calls
/// `progress(done, total)` after each latent frame; it looks at `cancel` between latent frames and inside them.
pub trait VaeDecoder {
    fn decode(&self, latent: &[f32], dims: LatentDims, cancel: &AtomicBool, progress: &dyn Fn(u32, u32)) -> Result<Vec<Vec<u8>>, String>;
    /// Encodes one 8-bit RGB picture to the latent of the conditioned first frame (a full latent of `dims`; only frame 0 is read).
    fn encode_image(&self, _rgb: &[u8], _width: u32, _height: u32, _dims: LatentDims, _cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        Err("Starting from a picture is not available in this build.".into())
    }
}

/// Opens the three parts from the model folder, one at a time (the caller drops each before opening the next).
pub trait Loader: Send + Sync {
    fn text_encoder(&self, dir: &Path) -> Result<Box<dyn TextEncoder>, String>;
    fn denoiser(&self, dir: &Path) -> Result<Box<dyn Denoiser>, String>;
    fn vae(&self, dir: &Path) -> Result<Box<dyn VaeDecoder>, String>;
}

/// The numbers of the architecture the pipeline needs.
#[derive(Clone, Copy, Debug)]
pub struct PipeSpec {
    pub z: usize,
    pub vae_stride: u32,
    pub token_stride: u32,
    pub frames_per_latent: u32,
}

impl PipeSpec {
    /// Wan 2.2 TI2V 5B: 48 latent channels, VAE stride 16, DiT patch 2 (tokens every 32 pixels), 4 frames per latent frame.
    pub const WAN22_5B: PipeSpec = PipeSpec { z: 48, vae_stride: 16, token_stride: 32, frames_per_latent: 4 };

    pub fn dims(&self, width: u32, height: u32, frames: u32) -> LatentDims {
        LatentDims { c: self.z, f: sampler::latent_frames(frames, self.frames_per_latent), h: (height / self.vae_stride) as usize, w: (width / self.vae_stride) as usize }
    }
}

pub struct Pipeline<L: Loader> {
    pub loader: L,
    pub spec: PipeSpec,
}

impl<L: Loader> Pipeline<L> {
    pub fn new(loader: L) -> Self {
        Pipeline { loader, spec: PipeSpec::WAN22_5B }
    }
}

fn plant(n: u32) -> bool {
    super::plant(n)
}

fn cancelled(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::SeqCst) {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

/// Guidance is on when the scale is above 1 (1 = the conditional prediction alone).
pub fn uses_guidance(g: f32) -> bool {
    g > 1.0
}

impl<L: Loader> VideoBackend for Pipeline<L> {
    fn generate(&self, dir: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        let sp = self.spec;
        if req.width == 0 || req.height == 0 || req.width % sp.token_stride != 0 || req.height % sp.token_stride != 0 {
            return Err(format!("The size must be a multiple of {} pixels.", sp.token_stride));
        }
        if !super::catalog::frames_ok(req.frames, sp.frames_per_latent) {
            return Err(format!("The number of frames must be {}k+1.", sp.frames_per_latent));
        }
        if req.steps == 0 {
            return Err("At least one step is needed.".into());
        }
        let dims = sp.dims(req.width, req.height, req.frames);
        let guided = uses_guidance(req.guidance);

        // 1. the text: encoder in, prompt (and the negative prompt) read, encoder out
        progress(Progress { stage: "text", step: 0, steps: 1 });
        let mut hold: Option<Box<dyn TextEncoder>> = None;
        let (cond_text, uncond_text) = {
            let enc = self.loader.text_encoder(dir)?;
            cancelled(cancel)?;
            let c = enc.encode(&req.prompt, cancel)?;
            cancelled(cancel)?;
            let u = if guided && !plant(31) { Some(enc.encode(req.negative_prompt.as_deref().unwrap_or(""), cancel)?) } else { None };
            if plant(30) {
                hold = Some(enc); // planted: the text encoder stays in memory while the DiT loads
            }
            (c, u)
        };
        let _ = &hold;
        progress(Progress { stage: "text", step: 1, steps: 1 });
        cancelled(cancel)?;

        // 2. a starting picture (image-to-video): the VAE encodes it, then goes away
        let z0: Option<Vec<f32>> = match &req.first_frame {
            Some(rgb) => {
                let vae = self.loader.vae(dir)?;
                let z = vae.encode_image(rgb, req.width, req.height, dims, cancel)?;
                if z.len() != dims.len() {
                    return Err("The encoded picture has the wrong size.".into());
                }
                Some(z)
            }
            None => None,
        };
        cancelled(cancel)?;

        // 3. the sampling loop
        let mut x = sampler::initial_noise(req.seed, dims);
        if let Some(z) = &z0 {
            sampler::blend_first_frame(&mut x, z, dims);
        }
        let sig = sampler::sigmas(req.steps, req.shift);
        // UniPC (opt-in): its own schedule (sigma_max 0.999) and state; Euler keeps the schedule above
        let mut uni = (req.sampler == unipc::SamplerKind::UniPc).then(|| unipc::UniPc::new(unipc::unipc_sigmas(req.steps, req.shift), 2, true));
        {
            let dit = self.loader.denoiser(dir)?;
            for i in 0..req.steps as usize {
                if !plant(33) {
                    cancelled(cancel)?;
                }
                progress(Progress { stage: "dit", step: i as u32, steps: req.steps });
                let t = match &uni {
                    Some(u) => unipc::unipc_timestep(u.sigma()),
                    None => sampler::timestep_of(sig[i]),
                };
                let mut ft = sampler::frame_timesteps(dims.f, t, z0.is_some());
                if plant(32) {
                    ft = vec![t; dims.f];
                }
                let cond = dit.forward(&x, dims, &ft, &cond_text, cancel)?;
                if !plant(33) {
                    cancelled(cancel)?;
                }
                let uncond = match &uncond_text {
                    Some(u) => {
                        let v = dit.forward(&x, dims, &ft, u, cancel)?;
                        if !plant(33) {
                            cancelled(cancel)?;
                        }
                        Some(v)
                    }
                    None => None,
                };
                if cond.len() != x.len() || uncond.as_ref().is_some_and(|u| u.len() != x.len()) {
                    return Err("The model returned a result of the wrong size.".into());
                }
                match uni.as_mut() {
                    Some(u) => unipc::step_unipc(&mut x, &cond, uncond.as_deref(), req.guidance, u, z0.as_deref(), dims),
                    None => sampler::step(&mut x, &cond, uncond.as_deref(), req.guidance, sig[i], sig[i + 1], z0.as_deref(), dims),
                }
            }
        }
        progress(Progress { stage: "dit", step: req.steps, steps: req.steps });
        if x.iter().any(|v| !v.is_finite()) {
            return Err("The model produced invalid numbers (not finite).".into());
        }
        cancelled(cancel)?;

        // a75, diagnosis only (BURITI_DIAG): the latent the decoder receives. The decoder was trained on latents with a mean near 0 and a
        // spread near 1 per channel; numbers far from that point at the transformer or at the number of steps, not at the decoder.
        if std::env::var_os("BURITI_DIAG").is_some() && dims.c > 0 {
            let per = dims.len() / dims.c;
            let stat = |v: &[f32]| {
                let n = v.len().max(1) as f64;
                let m = v.iter().map(|&a| f64::from(a)).sum::<f64>() / n;
                let s = (v.iter().map(|&a| (f64::from(a) - m).powi(2)).sum::<f64>() / n).sqrt();
                (m, s)
            };
            let (m, s) = stat(&x);
            let chans: Vec<(f64, f64)> = (0..dims.c).map(|c| stat(&x[c * per..(c + 1) * per])).collect();
            let worst_m = chans.iter().map(|c| c.0.abs()).fold(0.0, f64::max);
            let (lo_s, hi_s) = chans.iter().fold((f64::MAX, 0.0f64), |a, c| (a.0.min(c.1), a.1.max(c.1)));
            eprintln!("[video] diag latent before the decoder: {} values, mean {m:.3}, spread {s:.3}; per channel: largest |mean| {worst_m:.3}, spread {lo_s:.3} to {hi_s:.3}", x.len());
        }

        // 4. the VAE decodes the latent, frame by frame
        let vae = self.loader.vae(dir)?;
        progress(Progress { stage: "vae", step: 0, steps: dims.f as u32 });
        let frames = vae.decode(&x, dims, cancel, &|done, total| progress(Progress { stage: "vae", step: done, steps: total.max(1) }))?;
        cancelled(cancel)?;
        let want = (req.width as usize) * (req.height as usize) * 3;
        if (!plant(34) && frames.len() != req.frames as usize) || frames.iter().any(|f| f.len() != want) {
            return Err("The decoder returned the wrong number or size of frames.".into());
        }
        Ok(GenResult { frames, width: req.width, height: req.height, fps: req.fps })
    }
}
