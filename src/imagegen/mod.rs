//! Image generation in Buriti's own engine (CPU first): the shell AROUND the image engine.
//!
//! This module owns the contract with the engine (`ImageBackend`), the catalog of models (`catalog.rs`), the routes and the
//! one-job-at-a-time registry (`api.rs`), the PNG encoder (`png.rs`) and the page (`web/imagegen.js`). The engine itself
//! (operations, VAE, text encoder, UNet, scheduler, pipeline) lives in the sibling files `ops`, `weights`, `vae`, `clip_tokenizer`,
//! `clip`, `unet`, `sched`, `pipeline`, written by other hands; until `pipeline.rs` exists `real_backend()` returns `None`, the
//! routes answer `err_img_not_ready` and the page says so. The lead wires the real backend in `real_backend()`.
//!
//! Decisions (owner, 2026-12-10, and the lead; see the decision draft):
//! * Only Buriti's own engine generates images. No second engine, no stable-diffusion.cpp for users.
//! * The image model is loaded for the request and freed right after it (the backend does both inside `generate`); nothing is kept
//!   resident. Before the request starts the free RAM is checked (`err_img_ram` with the numbers).
//! * Nothing is stored: no prompt in the logs, no picture in the (encrypted) history. The user saves the PNG with a button; the prompt
//!   goes into the file (`tEXt`/`iTXt`, cut to 200 characters) only when the user ticks "keep the prompt in the file" (default off).
//! * No safety filter in this version (open decision of the owner).
//! * Models live in `models/imagegen/<id>/` (one folder per model; a folder without all its files is NOT installed). The model list
//!   of the other tabs never sees them.

pub mod api;
pub mod blocklist;
pub mod catalog;
pub mod clip;
pub mod clip_tokenizer;
pub mod flux2;
pub mod gallery;
pub mod lcm;
pub mod loadclock;
pub mod noise;
pub mod ops;
pub mod pipeline;
pub mod png;
pub mod sched;
pub mod sdxl;
pub mod taesd;
pub mod unet;
pub mod vae;
pub mod weights;
pub mod zimage;

#[cfg(test)]
pub(crate) mod tests;

use std::{
    path::Path,
    sync::{atomic::AtomicBool, Arc},
    time::Duration,
};

/// What the user asked for. The size is in pixels (the catalog says which sizes a model accepts); `guidance` 0 = a single UNet pass
/// (the distilled "turbo" models).
#[derive(Clone, Debug, PartialEq)]
pub struct GenRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: u64,
    pub guidance: f32,
    /// Use the small TAESD decoder when the model folder ships one next to the full decoder (`vae_tiny.safetensors`): about eight
    /// times faster, a little softer. `false` decodes with the full decoder. Folders without the extra file ignore it.
    pub fast_decode: bool,
}

/// A finished picture: `width * height * 3` bytes, 8-bit RGB, row after row.
#[derive(Clone, Debug)]
pub struct GenResult {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// A progress report of the backend. `stage` is `"text"` (reading the prompt), `"unet"` (drawing; `step` of `steps`) or `"vae"`
/// (decoding the picture). For `text` and `vae` use `step: 0, steps: 1` at the start and `step: 1, steps: 1` at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub stage: &'static str,
    pub step: u32,
    pub steps: u32,
}

/// The image engine. `model_path` is the FOLDER of the model (`models/imagegen/<id>/`, the files of the catalog entry). The backend
/// loads what it needs, generates and frees everything before returning (also on an error and on a cancel). It must look at `cancel`
/// between steps and between VAE blocks and return `Err("cancelled")` promptly when it is set; `progress` may be called often (the
/// caller does not flood anything with it). Errors are English, without the prompt.
pub trait ImageBackend: Send + Sync {
    fn generate(&self, model_path: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String>;
}

/// Test-only: `BURITI_PLANT_IG4=<n>` plants defect `n` in the real code to prove the tests reprove it (1 = `n` > 1 accepted, 2 = `/v1` without
/// the API key, 3 = size unchecked, 4 = a stop does nothing, 5 = the prompt is logged, 6 = `response_format` url accepted, 7 = two jobs at
/// once, 8 = no RAM check, 9 = the picture is written to the history folder, 10 = delete during generation, 11 = the prompt is always
/// written into the PNG, 12 = the blocklist is ignored, 13 = the blocklist window is 0, 14 = obfuscation is not undone, 15 = the picture is kept
/// although the setting is off, 16 = the disk cap is not enforced, 17 = delete does nothing, 19 = the recipe is not saved, 21 = status/result
/// of another device's job are shown). Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_IG4").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// The real engine (`pipeline::Pipeline`: CLIP text encoder, UNet, scheduler with Philox noise and the VAE or TAESD decoder).
pub fn real_backend() -> Option<Arc<dyn ImageBackend>> {
    Some(Arc::new(pipeline::Pipeline))
}

/// The backend a server on `port` uses: a test override, the diagnostic fake (debug builds with `BURITI_IMAGEGEN_FAKE=1`: a gradient
/// from the seed, to look at the page) or the real one.
pub fn backend_for(port: u16) -> Option<Arc<dyn ImageBackend>> {
    #[cfg(test)]
    if let Some(b) = tests::override_for(port) {
        return b;
    }
    let _ = port;
    if cfg!(buriti_dev) && std::env::var("BURITI_IMAGEGEN_FAKE").as_deref() == Ok("1") {
        return Some(Arc::new(FakeBackend { step_ms: 600 }));
    }
    real_backend()
}

/// A deterministic stand-in for tests and for looking at the page: a gradient that depends on the seed and the size, `steps` steps of
/// `step_ms` each (slept in slices of at most 5 ms so a cancel is honoured within a few milliseconds and progress is observable).
pub struct FakeBackend {
    pub step_ms: u64,
}

impl FakeBackend {
    fn nap(&self, cancel: &AtomicBool) -> Result<(), String> {
        let mut left = self.step_ms;
        while left > 0 {
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            let s = left.min(5);
            std::thread::sleep(Duration::from_millis(s));
            left -= s;
        }
        if cancel.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("cancelled".into());
        }
        Ok(())
    }
}

impl ImageBackend for FakeBackend {
    fn generate(&self, _model_path: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        progress(Progress { stage: "text", step: 0, steps: 1 });
        self.nap(cancel)?;
        progress(Progress { stage: "text", step: 1, steps: 1 });
        for s in 0..req.steps {
            progress(Progress { stage: "unet", step: s, steps: req.steps });
            self.nap(cancel)?;
        }
        progress(Progress { stage: "unet", step: req.steps, steps: req.steps });
        progress(Progress { stage: "vae", step: 0, steps: 1 });
        self.nap(cancel)?;
        let (w, h) = (req.width as usize, req.height as usize);
        let mut rgb = Vec::with_capacity(w * h * 3);
        let k = (req.seed % 251) as u32;
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 255 / w.max(1)) as u32 + k) as u8);
                rgb.push(((y * 255 / h.max(1)) as u32 + k * 3) as u8);
                rgb.push((((x + y) * 255 / (w + h).max(1)) as u32 + k * 7) as u8);
            }
        }
        progress(Progress { stage: "vae", step: 1, steps: 1 });
        Ok(GenResult { rgb, width: req.width, height: req.height })
    }
}
