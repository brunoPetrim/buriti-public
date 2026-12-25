//! Video generation in Buriti's own engine (CPU first): the shell AROUND the video engine, mirroring `src/imagegen/`.
//!
//! This module owns the contract with the engine (`VideoBackend`), the catalog (`catalog.rs`), the sampler (`sampler.rs`), the pipeline
//! that ties text encoder, DiT and VAE (`pipeline.rs`, written against three TRAITS so it is tested with fakes), the honest time and
//! memory verdicts (`verdict.rs`), the user's list of clips (`gallery.rs`), and the routes with the one-job-at-a-time registry (`api.rs`).
//! The real umT5 encoder, DiT and VAE (other hands) are plugged in `real_backend()` by the lead after the merge; until then
//! `real_backend()` returns `None`, the routes answer `err_vid_not_ready` and the page says so.
//!
//! Decisions (same as images, owner 2026-12-11, and the round-a23 contract): only the own engine generates video; the model is loaded for
//! the request and freed right after (the text encoder before the DiT is even loaded); the prompt is never logged; the recipe is always
//! kept and the clip only when the user switched that on; an acceptable-use notice must have been read on the device and the short
//! blocklist of the images applies; owner only (loopback, `lan.rs`); one job at a time, shared with Create image and the image Compare.
//! Models live in `models/videogen/<id>/`.

pub mod api;
pub mod catalog;
pub mod first_frame;
pub mod gallery;
pub mod pipeline;
pub mod real;
pub mod sampler;
pub mod unipc;
pub mod verdict;
pub mod wan_attn;
pub mod wan_dit;
pub mod wan_rope;
pub mod wan_weights;
pub mod wanvae;

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod real_tests;

use std::{
    path::Path,
    sync::{atomic::AtomicBool, Arc},
    time::Duration,
};

/// What the user asked for (already checked by the route).
#[derive(Clone, Debug, PartialEq)]
pub struct GenRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    /// pixel frames, always 4k+1
    pub frames: u32,
    pub steps: u32,
    pub seed: u64,
    /// 0 or 1 = a single forward per step (no guidance)
    pub guidance: f32,
    /// flow-matching shift of the schedule
    pub shift: f32,
    pub fps: u32,
    /// the starting picture as 8-bit RGB `width * height * 3` (image-to-video; `None` = text-to-video; made by `first_frame::prepare`).
    pub first_frame: Option<Vec<u8>>,
    /// the solver of the sampling loop (`unipc::SamplerKind`; Euler by default)
    pub sampler: unipc::SamplerKind,
}

/// A finished clip: `frames` pictures of `width * height * 3` bytes, 8-bit RGB.
#[derive(Clone, Debug)]
pub struct GenResult {
    pub frames: Vec<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

/// A progress report. `stage` is `"text"` (reading the prompt), `"dit"` (drawing; `step` of `steps`) or `"vae"` (decoding; `step` of
/// `steps` latent frames). Each stage starts with `step: 0` and ends with `step == steps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub stage: &'static str,
    pub step: u32,
    pub steps: u32,
}

/// The video engine. `model_path` is the FOLDER of the model. The backend loads what it needs, generates and frees everything before
/// returning (also on an error and on a cancel). It looks at `cancel` at every step and inside the VAE and returns `Err("cancelled")`
/// promptly when it is set. Errors are English, without the prompt.
pub trait VideoBackend: Send + Sync {
    fn generate(&self, model_path: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String>;
}

/// The writer of the playable file (agent w5, `video_out::write(frames, fps, format) -> bytes`). Until it is merged the shell uses a tiny
/// stand-in (`StubOut`); the lead replaces `out_for()` with the real writer. Returns the bytes and their content type.
pub trait VideoOut: Send + Sync {
    fn write(&self, frames: &[Vec<u8>], width: u32, height: u32, fps: u32, format: &str) -> Result<(Vec<u8>, &'static str), String>;
}

/// A stand-in container: `BVFR` + width, height, fps, count (u32 little endian) + the raw RGB frames. Not playable; tests and the
/// fake backend only. The content type is `application/x-buriti-frames`.
pub struct StubOut;

impl VideoOut for StubOut {
    fn write(&self, frames: &[Vec<u8>], width: u32, height: u32, fps: u32, _format: &str) -> Result<(Vec<u8>, &'static str), String> {
        let mut out = Vec::with_capacity(20 + frames.iter().map(|f| f.len()).sum::<usize>());
        out.extend_from_slice(b"BVFR");
        for v in [width, height, fps, frames.len() as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for f in frames {
            out.extend_from_slice(f);
        }
        Ok((out, "application/x-buriti-frames"))
    }
}

/// The writer a server on `port` uses: the real one of `video_out` (`real::RealOut`: animated WebP or APNG, whichever `video_out::pick` takes
/// among what can be written now). Test builds without an override keep the stand-in container so the HTTP tests of the shell can read frames.
pub fn out_for(port: u16) -> Arc<dyn VideoOut> {
    #[cfg(test)]
    {
        if let Some(o) = tests::out_override_for(port) {
            return o;
        }
        let _ = port;
        Arc::new(StubOut)
    }
    #[cfg(not(test))]
    {
        let _ = port;
        real::real_out()
    }
}

/// Test-only: `BURITI_PLANT_A23_VIDEO=<n>` plants defect `n` in the real code to prove the tests reprove it (1 = frames not 4k+1 accepted,
/// 2 = the size is not checked against the model, 3 = no notice needed, 4 = the blocklist is ignored, 5 = two jobs at once, 6 = a cancel does
/// nothing, 7 = the recipe is not saved, 8 = the prompt is logged, 9 = no RAM check, 10 = delete during generation, 11 = the clip is kept
/// although the setting is off, 12 = unused, 21 = Create image does not ask about a running video (in the image routes), 13 = frames above the model's maximum accepted,
/// 14 = a model with an unconfirmed licence is downloadable, 15 = the video bytes are returned for the wrong job id, 16 = steps above
/// the maximum accepted, 17 = a running picture job (or image Compare) is not asked about, 18 = the disk cap of kept videos is not enforced, 19 = delete does
/// nothing, 20 = the routes are not owner only (`lan.rs`), 22 = Create video does not ask about a running video comparison, 23 = delete does not ask it, 24 = Create
/// image does not ask it (in the image routes; the three are caught by `compare/video_http_tests.rs`), 30 = the text encoder stays loaded while the DiT loads, 31 = no unconditional
/// pass with guidance, 32 = the conditioned first frame is not given timestep 0, 33 = no cancel check between steps, 34 = the number of
/// decoded frames is not checked (the last five live in `pipeline.rs`), 40 = the frames of the Compare screen are not snapped to 4k+1 (`snap_frames`). The glue between the shell and the real engine has its own `BURITI_PLANT_A23_GLUE` (`real.rs`). Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A23_VIDEO").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// The real engine: umT5 text encoder, Wan DiT and Wan VAE tied by `pipeline::Pipeline` through `real::RealLoader`.
pub fn real_backend() -> Option<Arc<dyn VideoBackend>> {
    Some(Arc::new(pipeline::Pipeline::new(real::RealLoader::default())))
}

/// The backend a server on `port` uses: a test override, the diagnostic fake (debug builds with `BURITI_VIDEOGEN_FAKE=1`: a few coloured
/// frames with a moving bar, to look at the page) or the real one.
pub fn backend_for(port: u16) -> Option<Arc<dyn VideoBackend>> {
    #[cfg(test)]
    if let Some(b) = tests::override_for(port) {
        return b;
    }
    let _ = port;
    if cfg!(buriti_dev) && std::env::var("BURITI_VIDEOGEN_FAKE").as_deref() == Ok("1") {
        return Some(Arc::new(FakeBackend { step_ms: 400 }));
    }
    real_backend()
}

/// A deterministic stand-in for tests and for looking at the page: coloured frames (the colour comes from the seed) with a white bar that
/// moves across them, `steps` steps of `step_ms` each (slept in slices of at most 5 ms so a cancel is honoured within a few ms).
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

/// One fake frame: a seed-coloured background with a vertical white bar at the position of frame `i` of `n`.
pub fn fake_frame(width: u32, height: u32, seed: u64, i: u32, n: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let k = (seed % 251) as u32;
    let bar_w = (w / 8).max(1);
    let bar_x = if n <= 1 { 0 } else { (w - bar_w.min(w)) * i as usize / (n as usize - 1) };
    let mut rgb = Vec::with_capacity(w * h * 3);
    for _y in 0..h {
        for x in 0..w {
            if x >= bar_x && x < bar_x + bar_w {
                rgb.extend_from_slice(&[255, 255, 255]);
            } else {
                rgb.push((k * 5 % 200) as u8 + 20);
                rgb.push((k * 11 % 200) as u8 + 20);
                rgb.push((k * 17 % 200) as u8 + 20);
            }
        }
    }
    rgb
}

impl VideoBackend for FakeBackend {
    fn generate(&self, _model_path: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        progress(Progress { stage: "text", step: 0, steps: 1 });
        self.nap(cancel)?;
        progress(Progress { stage: "text", step: 1, steps: 1 });
        for s in 0..req.steps {
            progress(Progress { stage: "dit", step: s, steps: req.steps });
            self.nap(cancel)?;
        }
        progress(Progress { stage: "dit", step: req.steps, steps: req.steps });
        let lat = sampler::latent_frames(req.frames, 4) as u32;
        progress(Progress { stage: "vae", step: 0, steps: lat });
        for l in 0..lat {
            self.nap(cancel)?;
            progress(Progress { stage: "vae", step: l + 1, steps: lat });
        }
        let mut frames: Vec<Vec<u8>> = (0..req.frames).map(|i| fake_frame(req.width, req.height, req.seed, i, req.frames)).collect();
        // the fake shows the starting picture as its first frame, like the real one keeps it
        if let (Some(p), Some(f)) = (&req.first_frame, frames.first_mut()) {
            f.clone_from(p);
        }
        Ok(GenResult { frames, width: req.width, height: req.height, fps: req.fps })
    }
}

// ------------------------------------------------------------------------------------------------ what the Compare screen calls

/// What the video comparison asks for (it works in seconds and fps; the frame count is snapped here, see `snap_frames`).
#[derive(Clone, Debug, PartialEq)]
pub struct VidRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub steps: u32,
    pub seed: u64,
    pub guidance: f32,
}

/// A finished clip as a playable file.
#[derive(Clone, Debug)]
pub struct ClipOut {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub frames: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
}

/// The nearest frame count of the form `n*k + 1` (n = pixel frames per latent frame, 4 for Wan) that is at least 1 and at most `max`
/// (a tie rounds up; above the maximum the largest valid count is used).
pub fn snap_frames(frames: u32, per_latent: u32, max: u32) -> u32 {
    if plant(40) {
        return frames;
    }
    let n = per_latent.max(1);
    let f = frames.max(1);
    let s = ((f - 1 + n / 2) / n) * n + 1;
    if s > max.max(1) {
        ((max.max(1) - 1) / n) * n + 1
    } else {
        s
    }
}

/// An engine is available on the server of `port` (the real one, the diagnostic fake or a test override).
pub fn backend_available(port: u16) -> bool {
    backend_for(port).is_some()
}

/// Makes ONE clip of the model whose folder is `dir` (`models/videogen/<id>`) and returns the written file: snaps the frame count to 4k+1,
/// runs the backend (which frees the model before it returns) and writes the container chosen by `real::choose_format`.
pub fn run_one(port: u16, dir: &Path, req: &VidRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<ClipOut, String> {
    let backend = backend_for(port).ok_or_else(|| "Video generation is not available in this build yet.".to_string())?;
    let id = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let e = catalog::find(id).ok_or_else(|| "That video model is not in the catalog.".to_string())?;
    let frames = snap_frames(req.frames, e.arch.frames_per_latent, e.frames_max);
    // the Compare screen gives no negative prompt: the family default applies, as in Create video
    let negative = Some(catalog::default_negative(e.family)).filter(|n| !n.is_empty()).map(str::to_string);
    let g = GenRequest { prompt: req.prompt.clone(), negative_prompt: negative, width: req.width, height: req.height, frames, steps: req.steps, seed: req.seed, guidance: req.guidance, shift: e.shift, fps: e.fps, first_frame: None, sampler: Default::default() };
    let res = backend.generate(dir, &g, cancel, progress)?;
    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    let (bytes, mime) = out_for(port).write(&res.frames, res.width, res.height, res.fps, e.format)?;
    Ok(ClipOut { bytes, mime, frames: res.frames.len() as u32, fps: res.fps, width: res.width, height: res.height })
}

/// The acceptable-use notice of Create video was read on this device (the same store as the routes use).
pub fn notice_read(st: &crate::server::Shared, headers: &axum::http::HeaderMap) -> bool {
    let h = crate::lan::history_store(st, headers);
    gallery::Gallery::of(&h).load().map(|m| m.notice_ack).unwrap_or(false)
}

/// The length check and the short blocklist of Create video on a prompt (the Compare screen applies the same ones). Ok = the trimmed prompt.
pub fn check_prompt(prompt: &str) -> Result<String, (axum::http::StatusCode, String)> {
    use axum::http::StatusCode;
    let p = prompt.trim().to_string();
    if p.is_empty() || p.chars().count() > crate::imagegen::api::PROMPT_MAX_CHARS {
        let en = format!("Write a prompt of 1 to {} characters.", crate::imagegen::api::PROMPT_MAX_CHARS);
        return Err((StatusCode::BAD_REQUEST, crate::errcode::coded_owned("err_vid_prompt", vec![], en)));
    }
    if !plant(4) && crate::imagegen::blocklist::is_blocked(&p) {
        let en = "This text asks for a kind of video that Buriti does not make. Change the text and try again.".to_string();
        return Err((StatusCode::BAD_REQUEST, crate::errcode::coded_owned("err_vid_blocked", vec![], en)));
    }
    Ok(p)
}
