//! The text-to-image pipeline of the distilled SD models (SD-Turbo first): prompt -> tokens -> CLIP text encoder -> Philox noise ->
//! Euler steps of the UNet -> VAE -> 8-bit RGB. Implements `ImageBackend`: the model is read from the folder for this request and
//! every part is released as soon as it is no longer needed (the text encoder right after the prompt is encoded, the UNet before the
//! VAE runs), so the peak is the largest single part plus activations, not the sum.
//!
//! Folder layout (flat, as the catalog downloads it): `text_encoder.safetensors`, `unet.safetensors`, `vae.safetensors`,
//! `vocab.json`, `merges.txt`, and the optional `unet_config.json`, `scheduler_config.json` (SD-Turbo values when absent).
//!
//! Two model families share this path and are told apart by the folder, never by a name: the full `AutoencoderKL` decoder (SD-Turbo:
//! `vae.safetensors` with `decoder.conv_in`) and the tiny decoder TAESD (SDXS-512: `vae.safetensors` with `decoder.layers.N`, or
//! `vae_config.json` saying `AutoencoderTiny`). With the tiny decoder the default UNet is the SDXS one and the latent is not rescaled.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::clip::{ClipConfig, ClipTextEncoder};
use super::clip_tokenizer::ClipTokenizer;
use super::lcm::{self, LcmConfig, LcmSchedule};
use super::noise::Philox;
use super::ops::{self, Tensor};
use super::sched::{SchedConfig, Schedule};
use super::taesd::{self, Taesd, TaesdConfig};
use super::unet::{UNet, UNetConfig};
use super::vae::Vae;
use super::weights::Weights;
use super::{GenRequest, GenResult, ImageBackend, Progress};

/// The real image engine (wired by `real_backend()`).
pub struct Pipeline;

impl ImageBackend for Pipeline {
    fn generate(&self, model_path: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        run(model_path, req, cancel, progress, None).map(|(r, _)| r)
    }
}

/// Wall time per stage and the peak resident memory of the process afterwards (a number for the report; under load it says nothing
/// about speed).
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub text_s: f64,
    pub unet_s: f64,
    pub vae_s: f64,
    pub total_s: f64,
    pub peak_mb: f64,
    pub unet_step_s: Vec<f64>,
}

/// Peak resident set of this process in bytes (Windows: peak working set; Linux: VmHWM); 0 when unknown.
pub fn peak_resident_bytes() -> usize {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Pmc {
            cb: u32,
            page_fault_count: u32,
            peak_ws: usize,
            ws: usize,
            rest: [usize; 6],
        }
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(h: isize, p: *mut Pmc, cb: u32) -> i32;
        }
        let mut p = Pmc { cb: std::mem::size_of::<Pmc>() as u32, page_fault_count: 0, peak_ws: 0, ws: 0, rest: [0; 6] };
        // SAFETY: plain FFI call with a correctly sized, initialised struct.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) };
        p.peak_ws
    }
    #[cfg(not(windows))]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
            .unwrap_or(0)
            * 1024
    }
}

fn diag_on() -> bool {
    std::env::var("BURITI_DIAG").map(|v| v == "1").unwrap_or(false)
}

fn write_f32(dir: &Path, name: &str, data: &[f32]) -> Result<(), String> {
    let mut b = Vec::with_capacity(data.len() * 4);
    for v in data {
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join(name), b).map_err(|e| format!("cannot write {name}: {e}"))
}

/// Raw f32 dumps of the intermediate tensors plus `shapes.json`, for the stage-by-stage comparison with another implementation.
pub(crate) struct Dump<'a> {
    dir: &'a Path,
    shapes: Vec<(String, Vec<usize>)>,
}

impl<'a> Dump<'a> {
    pub(crate) fn put(&mut self, name: &str, t: &Tensor) -> Result<(), String> {
        write_f32(self.dir, &format!("{name}.f32"), &t.data)?;
        self.shapes.push((name.to_string(), t.shape.clone()));
        Ok(())
    }
    pub(crate) fn finish(&self, req: &GenRequest, timesteps: &[usize], sigmas: &[f64], init_sigma: f64) -> Result<(), String> {
        let mut o = serde_json::Map::new();
        for (n, s) in &self.shapes {
            o.insert(format!("{n}.f32"), serde_json::json!(s));
        }
        let j = serde_json::json!({
            "dtype": "f32 little-endian, row-major",
            "seed": req.seed, "steps": req.steps, "width": req.width, "height": req.height, "guidance": req.guidance,
            "timesteps": timesteps, "sigmas": sigmas, "init_sigma": init_sigma,
            "tensors": o,
        });
        std::fs::write(self.dir.join("shapes.json"), serde_json::to_string_pretty(&j).unwrap_or_default()).map_err(|e| format!("cannot write shapes.json: {e}"))
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::SeqCst) {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()))
}

/// The small decoder a folder ships NEXT TO its full one (`vae_tiny.safetensors` + `vae_tiny_config.json`), when both files are there.
pub(crate) fn tiny_extra_files(dir: &Path) -> Option<(std::path::PathBuf, &'static str)> {
    let w = dir.join("vae_tiny.safetensors");
    (w.is_file() && dir.join("vae_tiny_config.json").is_file()).then_some((w, "vae_tiny_config.json"))
}

/// Which decoder files to use: the extra small decoder when the request wants the fast decode and the folder ships it, else `None` (the
/// folder's own `vae.safetensors`). Planted defects (tests only): 11 the request for the full decoder is ignored, 12 the small decoder is never used.
pub(crate) fn pick_extra_decoder(dir: &Path, fast_decode: bool) -> Option<(std::path::PathBuf, &'static str)> {
    if (fast_decode || taesd::plant(11)) && !taesd::plant(12) {
        tiny_extra_files(dir)
    } else {
        None
    }
}

fn need_file(dir: &Path, name: &str) -> Result<std::path::PathBuf, String> {
    let p = dir.join(name);
    if p.is_file() {
        Ok(p)
    } else {
        Err(format!("the model folder has no {name}"))
    }
}

/// Which picture decoder the folder holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaeKind {
    /// `AutoencoderKL` (scaling factor 0.18215, GroupNorm + attention; SD-Turbo)
    Full,
    /// `AutoencoderTiny` / TAESD (scaling factor 1, plain convolutions; SDXS)
    Tiny,
}

/// Decides from `vae_config.json` (its `_class_name`) or, when the folder has none, from the tensor names of `vae.safetensors`.
pub fn detect_vae(dir: &Path) -> Result<VaeKind, String> {
    if taesd::plant(9) {
        return Ok(VaeKind::Full);
    }
    let cfg = dir.join("vae_config.json");
    if cfg.is_file() {
        let v: serde_json::Value = serde_json::from_str(&read_text(&cfg)?).map_err(|e| format!("vae config is not valid JSON: {e}"))?;
        return match v.get("_class_name").and_then(|x| x.as_str()) {
            Some("AutoencoderTiny") => Ok(VaeKind::Tiny),
            Some("AutoencoderKL") => Ok(VaeKind::Full),
            Some(other) => Err(format!("the picture decoder {other} is not supported by this engine")),
            None => Err("vae config: no _class_name".into()),
        };
    }
    let w = Weights::open(&need_file(dir, "vae.safetensors")?)?;
    Ok(if taesd::is_taesd(&w) { VaeKind::Tiny } else { VaeKind::Full })
}

/// The UNet of a folder that has no `unet_config.json`: the decoder tells the family.
pub fn default_unet(kind: VaeKind) -> UNetConfig {
    if kind == VaeKind::Tiny && !taesd::plant(10) {
        UNetConfig::sdxs_512()
    } else {
        UNetConfig::sd_turbo()
    }
}

/// True when `unet_config.json` of the folder has a `time_cond_proj_dim` (an LCM model: it takes the guidance as an input). Any problem
/// reading it counts as "no": the real parse that follows reports it.
fn folder_is_guided(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("unet_config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .is_some_and(|v| v.get("time_cond_proj_dim").is_some_and(|x| !x.is_null()))
}

pub fn validate_request(req: &GenRequest) -> Result<(), String> {
    validate_request_with(req, false)
}

/// `guided`: the model takes the guidance scale as an input (LCM), so the guidance must be 1 or more; the distilled models without
/// that input must get 0 (or 1).
pub fn validate_request_with(req: &GenRequest, guided: bool) -> Result<(), String> {
    if req.width == 0 || req.height == 0 || req.width % 64 != 0 || req.height % 64 != 0 {
        return Err("the picture width and height must be multiples of 64".into());
    }
    if req.width > 2048 || req.height > 2048 {
        return Err("the picture is larger than this engine accepts (2048 pixels per side)".into());
    }
    if req.steps == 0 || req.steps > 50 {
        return Err("the number of steps must be 1 to 50".into());
    }
    if guided {
        if !(req.guidance >= 1.0 && req.guidance <= 20.0) {
            return Err("this model takes a guidance scale from 1 to 20 (8 is the usual value)".into());
        }
    } else if req.guidance > 1.0 {
        return Err("this engine draws the distilled models without guidance (the guidance must be 0)".into());
    }
    Ok(())
}

/// Runs one image. `dump` (the `BURITI_IMG_DUMP` folder of the comparison test) receives the intermediate tensors.
pub(crate) fn run(
    dir: &Path,
    req: &GenRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(Progress),
    dump: Option<&Path>,
) -> Result<(GenResult, Report), String> {
    // a panic inside a kernel must come out as an error, never take the server down
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_inner(dir, req, cancel, progress, dump)));
    match r {
        Ok(x) => x,
        Err(_) => Err("the image engine failed unexpectedly".into()),
    }
}

fn run_inner(
    dir: &Path,
    req: &GenRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(Progress),
    dump: Option<&Path>,
) -> Result<(GenResult, Report), String> {
    validate_request_with(req, folder_is_guided(dir))?;
    check_cancel(cancel)?;
    // Z-Image (a transformer, GGUF files) has its own path
    if dir.join(super::zimage::DIT_FILE).is_file() {
        return super::zimage::run(dir, req, cancel, progress);
    }
    let t_all = Instant::now();
    // FLUX.2 klein has its own parts (`flux2/`), told by the files of the folder
    if super::flux2::is_flux2(dir) {
        return super::flux2::run(dir, req, cancel, progress);
    }
    let mut rep = Report::default();
    let mut dumper = match dump {
        Some(d) => {
            std::fs::create_dir_all(d).map_err(|e| format!("cannot create the dump folder: {e}"))?;
            Some(Dump { dir: d, shapes: vec![] })
        }
        None => None,
    };
    let vocab = need_file(dir, "vocab.json")?;
    let merges = need_file(dir, "merges.txt")?;
    let te_file = need_file(dir, "text_encoder.safetensors")?;
    let unet_file = need_file(dir, "unet.safetensors")?;
    let full_vae_file = need_file(dir, "vae.safetensors")?;
    let vae_kind = detect_vae(dir)?;
    // a folder that ships the small decoder next to the full one (LCM): the request picks which decodes the picture
    let tiny_extra = pick_extra_decoder(dir, req.fast_decode);
    let vae_file = tiny_extra.as_ref().map(|t| t.0.clone()).unwrap_or(full_vae_file);
    let ucfg = match dir.join("unet_config.json") {
        p if p.is_file() => UNetConfig::from_json(&read_text(&p)?)?,
        _ => default_unet(vae_kind),
    };
    // a Stable Diffusion XL folder (the added text and size conditioning) has its own text, schedule and decode path (`sdxl.rs`); the
    // code below stays exactly the one of SD-Turbo, SDXS and LCM
    if ucfg.add_embed.is_some() {
        let files = super::sdxl::Files { dir, vocab: &vocab, merges: &merges, te: &te_file, unet: &unet_file, vae: &vae_file };
        return super::sdxl::run_sdxl(&files, &ucfg, req, cancel, progress, dumper.as_mut(), t_all);
    }
    // a model with a guidance input is an LCM model: its own scheduler (fresh noise between steps), one UNet pass per step, the
    // guidance embedding as the extra input; every other model keeps the Euler path
    let lcm_plan: Option<(LcmSchedule, Vec<f32>)> = match ucfg.time_cond_dim {
        Some(d) => {
            let lcfg = LcmConfig::from_json(&read_text(&need_file(dir, "scheduler_config.json")?)?)?;
            Some((LcmSchedule::new(&lcfg, req.steps as usize)?, lcm::guidance_embedding(req.guidance as f64, d)))
        }
        None => None,
    };
    let sched = if lcm_plan.is_some() {
        None
    } else {
        let scfg = match dir.join("scheduler_config.json") {
            p if p.is_file() => SchedConfig::from_json(&read_text(&p)?)?,
            _ => SchedConfig::sd_turbo(),
        };
        Some(Schedule::new(&scfg, req.steps as usize)?)
    };

    // ---- text ----
    progress(Progress { stage: "text", step: 0, steps: 1 });
    let t0 = Instant::now();
    let ctx = {
        let loading = super::loadclock::span();
        let w = Weights::open(&te_file)?;
        let ccfg = ClipConfig::detect(&w, "text_model.")?;
        // SD 2.x (width 1024) pads with "!" (id 0); SD 1.x / SDXS (width 768) with the end token
        let pad = if ccfg.width == 1024 { 0 } else { 49407 };
        let tok = ClipTokenizer::from_files(&vocab, &merges, pad)?;
        let ids = tok.encode(&req.prompt);
        let enc = ClipTextEncoder::new(&w, ccfg, "text_model.")?;
        drop(loading);
        check_cancel(cancel)?;
        let c = enc.encode(&ids)?;
        if c.shape.len() != 3 || c.shape[2] != ucfg.cross_dim {
            return Err(format!("the text encoder gives {} features but the UNet takes {}", c.shape.last().copied().unwrap_or(0), ucfg.cross_dim));
        }
        c
        // the encoder and its weights are dropped here
    };
    rep.text_s = t0.elapsed().as_secs_f64();
    progress(Progress { stage: "text", step: 1, steps: 1 });
    check_cancel(cancel)?;

    // ---- noise ----
    let (lh, lw) = ((req.height / 8) as usize, (req.width / 8) as usize);
    let shape = [1usize, ucfg.in_channels, lh, lw];
    let mut rng = Philox::new(req.seed);
    let noise = rng.randn(shape.iter().product());
    let mut x = match &sched {
        Some(s) => s.initial_latent(&noise, &shape)?,
        None => Tensor::new(shape.to_vec(), noise.clone())?, // LCM: the initial noise has standard deviation 1
    };
    if let Some(d) = dumper.as_mut() {
        d.put("noise", &Tensor::new(shape.to_vec(), noise.clone())?)?;
        d.put("text_context", &ctx)?;
        d.put("latent_init", &x)?;
    }
    drop(noise);

    // ---- unet ----
    let t1 = Instant::now();
    {
        let loading = super::loadclock::span();
        let w = Weights::open(&unet_file)?;
        let unet = UNet::load(&w, ucfg.clone())?;
        drop(loading);
        let n = req.steps as usize;
        for k in 0..n {
            check_cancel(cancel)?;
            progress(Progress { stage: "unet", step: k as u32, steps: n as u32 });
            let ts = Instant::now();
            let eps = match (&sched, &lcm_plan) {
                (Some(s), _) => {
                    let inp = s.scale_input(&x, k);
                    unet.forward(&inp, s.timesteps[k] as f32, &ctx, cancel, &|_| {})?
                }
                (None, Some((l, cond))) => unet.forward_cond(&x, l.timesteps[k] as f32, &ctx, Some(cond), cancel, &|_| {})?,
                (None, None) => return Err("no schedule".into()),
            };
            if let Some(d) = dumper.as_mut() {
                d.put(&format!("unet_out_{k}"), &eps)?;
            }
            match (&sched, &lcm_plan) {
                (Some(s), _) => s.step(&mut x, &eps, k)?,
                (None, Some((l, _))) => {
                    // the fresh noise of step k is the next draw of the generator (Philox offset k + 1); the last step has none
                    let fresh = if k + 1 < n { Some(rng.randn(x.data.len())) } else { None };
                    if let (Some(d), Some(z)) = (dumper.as_mut(), &fresh) {
                        d.put(&format!("noise_step_{k}"), &Tensor::new(x.shape.clone(), z.clone())?)?;
                    }
                    l.step(&mut x, &eps, k, fresh.as_deref())?;
                    if let Some(d) = dumper.as_mut() {
                        d.put(&format!("latent_after_{k}"), &x)?;
                    }
                }
                (None, None) => {}
            }
            rep.unet_step_s.push(ts.elapsed().as_secs_f64());
        }
        progress(Progress { stage: "unet", step: n as u32, steps: n as u32 });
        // the UNet weights are unmapped here
    }
    drop(ctx);
    rep.unet_s = t1.elapsed().as_secs_f64();
    if let Some(d) = dumper.as_mut() {
        d.put("latent_final", &x)?;
    }

    // ---- vae ----
    progress(Progress { stage: "vae", step: 0, steps: 1 });
    let t2 = Instant::now();
    let img = {
        let loading = super::loadclock::span();
        let w = Weights::open(&vae_file)?;
        let kind = if tiny_extra.is_some() { VaeKind::Tiny } else { vae_kind };
        let img = match kind {
            VaeKind::Full => {
                // the scaling factor of `vae_config.json` (0.18215 for SD, so the same number as before; 0.13025 for SDXL)
                let vae = Vae::load_config(&w, super::vae::VaeConfig { scaling: super::sdxl::vae_scaling(dir)?, ..Default::default() })?;
                drop(loading);
                vae.decode(&x, &|_| {}, cancel)?
            }
            VaeKind::Tiny => {
                let cfg_file = match &tiny_extra {
                    Some(t) => dir.join(&t.1),
                    None => dir.join("vae_config.json"),
                };
                let tcfg = match cfg_file {
                    p if p.is_file() => TaesdConfig::from_json(&read_text(&p)?)?,
                    _ => TaesdConfig::sdxs(),
                };
                let tiny = Taesd::load(&w, tcfg)?;
                drop(loading);
                tiny.decode(&x, &|_| {}, cancel)?
            }
        };
        img
    };
    rep.vae_s = t2.elapsed().as_secs_f64();
    progress(Progress { stage: "vae", step: 1, steps: 1 });
    if img.width != req.width as usize || img.height != req.height as usize || img.rgb.len() != img.width * img.height * 3 {
        return Err("the decoded picture has an unexpected size".into());
    }
    if let Some(d) = dumper.as_ref() {
        match (&sched, &lcm_plan) {
            (Some(s), _) => d.finish(req, &s.timesteps, &s.sigmas, s.init_sigma)?,
            (None, Some((l, _))) => d.finish(req, &l.timesteps, &[], 1.0)?,
            (None, None) => {}
        }
    }
    rep.total_s = t_all.elapsed().as_secs_f64();
    rep.peak_mb = peak_resident_bytes() as f64 / 1048576.0;
    if diag_on() {
        eprintln!(
            "[imagegen] text {:.2}s, unet {:.2}s ({} steps: {:?}), vae {:.2}s, total {:.2}s, peak resident {:.0} MiB",
            rep.text_s,
            rep.unet_s,
            req.steps,
            rep.unet_step_s.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>(),
            rep.vae_s,
            rep.total_s,
            rep.peak_mb
        );
        eprintln!("[imagegen] ops: {}", ops::diag_report());
    }
    Ok((GenResult { rgb: img.rgb, width: req.width, height: req.height }, rep))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn req(w: u32, h: u32, steps: u32) -> GenRequest {
        GenRequest { prompt: "x".into(), negative_prompt: None, width: w, height: h, steps, seed: 1, guidance: 0.0, fast_decode: true }
    }

    #[test]
    fn request_validation() {
        assert!(validate_request(&req(512, 512, 1)).is_ok());
        assert!(validate_request(&req(256, 384, 4)).is_ok());
        assert!(validate_request(&req(500, 512, 1)).is_err());
        assert!(validate_request(&req(0, 512, 1)).is_err());
        assert!(validate_request(&req(512, 512, 0)).is_err());
        assert!(validate_request(&req(4096, 512, 1)).is_err());
        let mut r = req(512, 512, 1);
        r.guidance = 7.5;
        assert!(validate_request(&r).is_err());
    }

    /// A model with a guidance input (LCM) takes 1 to 20 and refuses 0; the others keep refusing more than 1.
    #[test]
    fn guided_models_take_a_guidance_scale_and_the_others_do_not() {
        let mut r = req(512, 512, 4);
        for (g, ok) in [(8.0f32, true), (1.0, true), (20.0, true), (0.0, false), (0.5, false), (21.0, false), (f32::NAN, false)] {
            r.guidance = g;
            assert_eq!(validate_request_with(&r, true).is_ok(), ok, "guidance {g}");
        }
        r.guidance = 8.0;
        assert!(validate_request_with(&r, false).is_err());
        r.guidance = 0.0;
        assert!(validate_request_with(&r, false).is_ok());
    }

    #[test]
    fn a_folder_is_guided_when_its_unet_config_says_so() {
        let d = tmp("guided");
        assert!(!folder_is_guided(&d));
        std::fs::write(d.join("unet_config.json"), r#"{"time_cond_proj_dim":256}"#).unwrap();
        assert!(folder_is_guided(&d));
        std::fs::write(d.join("unet_config.json"), r#"{"time_cond_proj_dim":null}"#).unwrap();
        assert!(!folder_is_guided(&d));
        std::fs::write(d.join("unet_config.json"), "not json").unwrap();
        assert!(!folder_is_guided(&d));
    }

    #[test]
    fn missing_files_and_cancel_are_errors_not_panics() {
        let d = std::env::temp_dir().join(format!("buriti-ig3-empty-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let e = run(&d, &req(64, 64, 1), &AtomicBool::new(false), &|_| {}, None).err().unwrap();
        assert!(e.contains("vocab.json"), "{e}");
        let e = run(&d, &req(64, 64, 1), &AtomicBool::new(true), &|_| {}, None).err().unwrap();
        assert_eq!(e, "cancelled");
        let e = run(&d.join("nope"), &req(64, 64, 1), &AtomicBool::new(false), &|_| {}, None).err().unwrap();
        assert!(e.contains("vocab.json"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    fn tmp(tag: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("buriti-ig5-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A safetensors file with the given tensor names (one F32 value each, shape [1]).
    fn write_st(path: &Path, names: &[&str]) {
        let mut hdr = serde_json::Map::new();
        for (i, n) in names.iter().enumerate() {
            hdr.insert(n.to_string(), serde_json::json!({"dtype": "F32", "shape": [1], "data_offsets": [i * 4, i * 4 + 4]}));
        }
        let h = serde_json::to_string(&hdr).unwrap();
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(h.as_bytes());
        b.extend(std::iter::repeat(0u8).take(names.len() * 4));
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn the_decoder_is_told_by_the_config_or_by_the_tensor_names() {
        // config wins
        let d = tmp("cfg");
        std::fs::write(d.join("vae_config.json"), r#"{"_class_name":"AutoencoderTiny"}"#).unwrap();
        assert_eq!(detect_vae(&d).unwrap(), VaeKind::Tiny);
        std::fs::write(d.join("vae_config.json"), r#"{"_class_name":"AutoencoderKL"}"#).unwrap();
        assert_eq!(detect_vae(&d).unwrap(), VaeKind::Full);
        std::fs::write(d.join("vae_config.json"), r#"{"_class_name":"VQModel"}"#).unwrap();
        assert!(detect_vae(&d).unwrap_err().contains("VQModel"));
        std::fs::write(d.join("vae_config.json"), "{}").unwrap();
        assert!(detect_vae(&d).is_err());
        // no config: the tensor names decide
        let d = tmp("names");
        assert!(detect_vae(&d).unwrap_err().contains("vae.safetensors"));
        write_st(&d.join("vae.safetensors"), &["decoder.layers.0.weight", "decoder.layers.0.bias", "encoder.layers.0.weight"]);
        assert_eq!(detect_vae(&d).unwrap(), VaeKind::Tiny);
        write_st(&d.join("vae.safetensors"), &["decoder.conv_in.weight", "decoder.conv_in.bias", "post_quant_conv.weight"]);
        assert_eq!(detect_vae(&d).unwrap(), VaeKind::Full);
        // a file that is not safetensors is an error, not a guess
        std::fs::write(d.join("vae.safetensors"), b"not a model").unwrap();
        assert!(detect_vae(&d).is_err());
    }

    /// LCM ships a small decoder next to the full one: the request picks, a half-downloaded pair counts as absent, other folders ignore it.
    #[test]
    fn the_request_picks_between_the_small_and_the_full_decoder() {
        let d = tmp("pick");
        assert!(pick_extra_decoder(&d, true).is_none(), "no extra decoder in the folder");
        write_st(&d.join("vae_tiny.safetensors"), &["decoder.layers.0.weight"]);
        assert!(pick_extra_decoder(&d, true).is_none(), "the config is missing: not a usable pair");
        std::fs::write(d.join("vae_tiny_config.json"), r#"{"_class_name":"AutoencoderTiny"}"#).unwrap();
        let (f, c) = pick_extra_decoder(&d, true).expect("fast decode with the pair present");
        assert_eq!(f, d.join("vae_tiny.safetensors"));
        assert_eq!(c, "vae_tiny_config.json");
        assert!(pick_extra_decoder(&d, false).is_none(), "the full decoder was asked for");
        std::fs::remove_file(d.join("vae_tiny.safetensors")).unwrap();
        assert!(pick_extra_decoder(&d, true).is_none(), "the weights are missing");
    }

    #[test]
    fn the_default_unet_follows_the_decoder() {
        assert_eq!(default_unet(VaeKind::Tiny), UNetConfig::sdxs_512());
        assert_eq!(default_unet(VaeKind::Full), UNetConfig::sd_turbo());
        assert_eq!(UNetConfig::sdxs_512().cross_dim, 768);
    }

    /// The SDXS repository ships the scheduler of SD-Turbo (Euler, trailing, scaled_linear): one step is the timestep 999.
    #[test]
    fn the_sdxs_scheduler_config_gives_one_step_at_999() {
        let j = r#"{"_class_name":"EulerDiscreteScheduler","beta_end":0.012,"beta_schedule":"scaled_linear","beta_start":0.00085,"clip_sample":false,"interpolation_type":"linear","num_train_timesteps":1000,"prediction_type":"epsilon","set_alpha_to_one":false,"steps_offset":1,"timestep_spacing":"trailing","use_karras_sigmas":false}"#;
        let c = SchedConfig::from_json(j).unwrap();
        assert_eq!(c, SchedConfig::sd_turbo());
        let s = Schedule::new(&c, 1).unwrap();
        assert_eq!(s.timesteps, vec![999usize]);
    }

    /// Everything for a real run, driven by environment variables (the lead's comparison with stable-diffusion.cpp):
    /// `BURITI_IMG_MODEL` (folder), `BURITI_IMG_PROMPT`, `BURITI_IMG_SEED`, `BURITI_IMG_STEPS`, `BURITI_IMG_SIZE` (pixels per side, or
    /// `WxH`), `BURITI_IMG_OUT` (PNG path), `BURITI_IMG_DUMP` (folder for the raw f32 intermediates). Take the model mutex first.
    /// `cargo test --bin buriti generate_to_png -- --ignored --nocapture`, or the test executable directly.
    #[test]
    #[ignore]
    fn generate_to_png() {
        let model = PathBuf::from(std::env::var("BURITI_IMG_MODEL").expect("BURITI_IMG_MODEL"));
        let prompt = std::env::var("BURITI_IMG_PROMPT").unwrap_or_else(|_| "a red apple on a wooden table".into());
        let seed: u64 = std::env::var("BURITI_IMG_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(42);
        let steps: u32 = std::env::var("BURITI_IMG_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let size = std::env::var("BURITI_IMG_SIZE").unwrap_or_else(|_| "512".into());
        let (w, h) = match size.split_once('x') {
            Some((a, b)) => (a.parse().expect("width"), b.parse().expect("height")),
            None => {
                let s: u32 = size.parse().expect("BURITI_IMG_SIZE");
                (s, s)
            }
        };
        let out = PathBuf::from(std::env::var("BURITI_IMG_OUT").unwrap_or_else(|_| "image.png".into()));
        let dump = std::env::var("BURITI_IMG_DUMP").ok().map(PathBuf::from);
        let guidance: f32 = std::env::var("BURITI_IMG_GUIDANCE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let r = GenRequest { prompt, negative_prompt: None, width: w, height: h, steps, seed, guidance, fast_decode: std::env::var("BURITI_IMG_DECODER").map(|v| v != "full").unwrap_or(true) };
        let (res, rep) = run(&model, &r, &AtomicBool::new(false), &|p| eprintln!("progress {} {}/{}", p.stage, p.step, p.steps), dump.as_deref()).expect("generation failed");
        let img = super::super::vae::RgbImage { width: res.width as usize, height: res.height as usize, rgb: res.rgb };
        img.write_png(&out).expect("png");
        let mean = img.rgb.iter().map(|&v| v as f64).sum::<f64>() / img.rgb.len() as f64;
        println!(
            "IMAGE {} {}x{} steps={} seed={} text={:.1}s unet={:.1}s (per step {:?}) vae={:.1}s total={:.1}s peak_resident={:.0}MiB mean_pixel={:.1}",
            out.display(),
            w,
            h,
            steps,
            seed,
            rep.text_s,
            rep.unet_s,
            rep.unet_step_s,
            rep.vae_s,
            rep.total_s,
            rep.peak_mb,
            mean
        );
    }
}
