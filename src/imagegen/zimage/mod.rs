//! Z-Image-Turbo (Tongyi-MAI, 6B single-stream DiT, Apache-2.0) in the image engine. EXPERIMENTAL: tested with small synthetic
//! models only, never run on the real weights.
//!
//! Folder: `zimage_dit.gguf` (leejet Q4_K), `text_encoder.gguf` (Qwen3 4B Q4_K_M, Apache-2.0), `vae.safetensors` (the 16-channel
//! FLUX.1 [schnell] autoencoder, Apache-2.0, byte-identical in the Z-Image repository) and `vae_config.json`. The three parts are
//! loaded one after the other and each is released before the next, so the peak is the largest one plus activations.

pub mod dit;
pub mod te;

#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::catalog::{ImgEntry, ImgFile};
use super::noise::Philox;
use super::ops::Tensor;
use super::pipeline::{peak_resident_bytes, Report};
use super::vae::{Vae, VaeConfig};
use super::weights::Weights;
use super::{GenRequest, GenResult, Progress};
use crate::native::gguf::Gguf;

/// The file that marks a Z-Image folder.
pub const DIT_FILE: &str = "zimage_dit.gguf";
const TE_FILE: &str = "text_encoder.gguf";

/// Flow-matching shift of `scheduler_config.json`.
const SHIFT: f64 = 3.0;
/// `scaling_factor` and `shift_factor` of the published `vae/config.json`.
const VAE_SCALING: f32 = 0.3611;
const VAE_SHIFT: f32 = 0.1159;

/// Test-only planted defects: `BURITI_PLANT_A26_ZIMAGE=<n>`.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A26_ZIMAGE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// `steps + 1` noise levels: `linspace(1, 1/steps)` shifted by 3, then 0.
pub(crate) fn sigmas(steps: usize) -> Vec<f64> {
    let shift = if plant(9) { 1.0 } else { SHIFT };
    let mut v: Vec<f64> = (0..steps)
        .map(|i| {
            let s = if steps == 1 { 1.0 } else { 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1) as f64 };
            shift * s / (1.0 + (shift - 1.0) * s)
        })
        .collect();
    v.push(0.0);
    v
}

/// The time the network is given at noise level `sigma`.
pub(crate) fn model_time(sigma: f64) -> f32 {
    (if plant(10) { sigma } else { 1.0 - sigma }) as f32
}

/// One Euler step; the velocity is the NEGATED network output.
pub(crate) fn euler_step(x: &mut [f32], out: &[f32], sigma: f64, next: f64) {
    let dt = (next - sigma) as f32;
    let sign = if plant(8) { 1.0 } else { -1.0 };
    x.iter_mut().zip(out).for_each(|(x, o)| *x += dt * sign * o);
}

/// Latent as the decoder wants it: `x / scaling + shift`.
pub(crate) fn unscale(x: &mut [f32], scaling: f32, shift: f32) {
    let shift = if plant(15) { 0.0 } else { shift };
    x.iter_mut().for_each(|v| *v = *v / scaling + shift);
}

fn vae_factors(dir: &Path) -> Result<(f32, f32), String> {
    let p = dir.join("vae_config.json");
    if !p.is_file() {
        return Ok((VAE_SCALING, VAE_SHIFT));
    }
    let text = std::fs::read_to_string(&p).map_err(|e| format!("cannot read vae_config.json: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("vae config is not valid JSON: {e}"))?;
    let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map_or(d, |x| x as f32);
    let scaling = f("scaling_factor", VAE_SCALING);
    if !(scaling > 0.0) {
        return Err("vae config: scaling_factor must be positive".into());
    }
    Ok((scaling, f("shift_factor", VAE_SHIFT)))
}

/// Draws one picture (called by `pipeline::run` for a folder that holds `zimage_dit.gguf`).
pub(crate) fn run(dir: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<(GenResult, Report), String> {
    let check = || if cancel.load(Ordering::SeqCst) { Err("cancelled".to_string()) } else { Ok(()) };
    if req.width % 16 != 0 || req.height % 16 != 0 {
        return Err("the picture width and height must be multiples of 16".into());
    }
    for f in [DIT_FILE, TE_FILE, "vae.safetensors"] {
        if !dir.join(f).is_file() {
            return Err(format!("the model folder has no {f}"));
        }
    }
    let t_all = Instant::now();
    let mut rep = Report::default();

    progress(Progress { stage: "text", step: 0, steps: 1 });
    check()?;
    let t0 = Instant::now();
    let cap = te::encode(&dir.join(TE_FILE), &req.prompt)?;
    rep.text_s = t0.elapsed().as_secs_f64();
    progress(Progress { stage: "text", step: 1, steps: 1 });
    check()?;

    let (lh, lw) = ((req.height / 8) as usize, (req.width / 8) as usize);
    let n = req.steps as usize;
    let t1 = Instant::now();
    let (mut x, channels) = {
        let loading = super::loadclock::span();
        let g = Gguf::open_weights(&dir.join(DIT_FILE))?;
        let model = dit::Dit::load(&g, dit::DitConfig::z_image())?;
        drop(loading);
        let channels = model.channels();
        let mut x = Philox::new(req.seed).randn(channels * lh * lw);
        let s = sigmas(n);
        for k in 0..n {
            check()?;
            progress(Progress { stage: "unet", step: k as u32, steps: n as u32 });
            let ts = Instant::now();
            let out = model.forward(&x, lh, lw, &cap, model_time(s[k]), cancel)?;
            euler_step(&mut x, &out, s[k], s[k + 1]);
            rep.unet_step_s.push(ts.elapsed().as_secs_f64());
        }
        progress(Progress { stage: "unet", step: n as u32, steps: n as u32 });
        (x, channels)
        // the DiT is unmapped here
    };
    drop(cap);
    rep.unet_s = t1.elapsed().as_secs_f64();

    progress(Progress { stage: "vae", step: 0, steps: 1 });
    check()?;
    let t2 = Instant::now();
    let (scaling, shift) = vae_factors(dir)?;
    unscale(&mut x, scaling, shift);
    let latent = Tensor::new(vec![1, channels, lh, lw], x)?;
    let img = {
        let loading = super::loadclock::span();
        let w = Weights::open(&dir.join("vae.safetensors"))?;
        // the latent is already unscaled above
        let vae = Vae::load_config(&w, VaeConfig { scaling: 1.0, ..Default::default() })?;
        drop(loading);
        vae.decode(&latent, &|_| {}, cancel)?
    };
    rep.vae_s = t2.elapsed().as_secs_f64();
    progress(Progress { stage: "vae", step: 1, steps: 1 });
    if img.width != req.width as usize || img.height != req.height as usize {
        return Err("the decoded picture has an unexpected size".into());
    }
    rep.total_s = t_all.elapsed().as_secs_f64();
    rep.peak_mb = peak_resident_bytes() as f64 / 1048576.0;
    Ok((GenResult { rgb: img.rgb, width: req.width, height: req.height }, rep))
}

macro_rules! hf {
    ($repo:literal, $rev:literal, $path:literal) => {
        concat!("https://huggingface.co/", $repo, "/resolve/", $rev, "/", $path)
    };
}

/// The catalog row (listed by `imagegen::catalog::CATALOG`). Hashes: `X-Linked-ETag` of the large files; the two small files were
/// downloaded and hashed.
pub const ENTRY: ImgEntry = ImgEntry {
    id: "z-image-turbo",
    name: "Z-Image-Turbo (Tongyi-MAI)",
    family: "Z-Image",
    files: &[
        ImgFile { name: DIT_FILE, url: hf!("leejet/Z-Image-Turbo-GGUF", "c61c0e422dc8b541b7548cf33a4ef8302b0f8085", "z_image_turbo-Q4_K.gguf"), size: 3_864_250_304, sha256: "14b375ab4f226bc5378f68f37e899ef3c2242b8541e61e2bc1aff40976086fbd" },
        ImgFile { name: TE_FILE, url: hf!("unsloth/Qwen3-4B-GGUF", "22c9fc8a8c7700b76a1789366280a6a5a1ad1120", "Qwen3-4B-Q4_K_M.gguf"), size: 2_497_281_312, sha256: "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a" },
        ImgFile { name: "vae.safetensors", url: hf!("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6", "vae/diffusion_pytorch_model.safetensors"), size: 167_666_902, sha256: "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3" },
        ImgFile { name: "vae_config.json", url: hf!("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6", "vae/config.json"), size: 805, sha256: "e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd" },
        // the Z-Image repository ships no license file: the Apache 2.0 text of the text encoder's repository is kept next to the weights
        ImgFile { name: "LICENSE.md", url: hf!("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "LICENSE"), size: 11_343, sha256: "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e" },
    ],
    license: "Apache-2.0",
    license_url: "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/README.md",
    license_note: "Free to use, including commercially, under the Apache 2.0 license: the picture model (Tongyi-MAI), the text encoder (Qwen3 4B) and the picture decoder (the FLUX.1 schnell autoencoder) are all published under it. Pictures can be wrong: check faces, hands and any written text. Experimental: this model has been tested with small synthetic models only, never compared with a reference picture.",
    min_ram_mb: 6500,
    default_steps: 8,
    max_steps: 8,
    default_size: 512,
    sizes: &[256, 384, 512, 768],
    guidance: 0.0,
    speed_note: "very slow on a processor: perhaps 30 to 90 minutes for a 512 x 512 picture in 8 steps on a 2-core laptop, and about a third of that for 256 x 256 (an estimate from the layer sizes, not measured); it downloads 6.5 GB and needs about 6.5 GB of free memory",
    experimental: true,
};
