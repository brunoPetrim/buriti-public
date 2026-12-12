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
struct Dump<'a> {
    dir: &'a Path,
    shapes: Vec<(String, Vec<usize>)>,
}

impl<'a> Dump<'a> {
    fn put(&mut self, name: &str, t: &Tensor) -> Result<(), String> {
        write_f32(self.dir, &format!("{name}.f32"), &t.data)?;
        self.shapes.push((name.to_string(), t.shape.clone()));
        Ok(())
    }
    fn finish(&self, req: &GenRequest, sched: &Schedule) -> Result<(), String> {
        let mut o = serde_json::Map::new();
        for (n, s) in &self.shapes {
            o.insert(format!("{n}.f32"), serde_json::json!(s));
        }
        let j = serde_json::json!({
            "dtype": "f32 little-endian, row-major",
            "seed": req.seed, "steps": req.steps, "width": req.width, "height": req.height,
            "timesteps": sched.timesteps, "sigmas": sched.sigmas, "init_sigma": sched.init_sigma,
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

pub fn validate_request(req: &GenRequest) -> Result<(), String> {
    if req.width == 0 || req.height == 0 || req.width % 64 != 0 || req.height % 64 != 0 {
        return Err("the picture width and height must be multiples of 64".into());
    }
    if req.width > 2048 || req.height > 2048 {
        return Err("the picture is larger than this engine accepts (2048 pixels per side)".into());
    }
    if req.steps == 0 || req.steps > 50 {
        return Err("the number of steps must be 1 to 50".into());
    }
    if req.guidance > 1.0 {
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
    validate_request(req)?;
    check_cancel(cancel)?;
    let t_all = Instant::now();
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
    let vae_file = need_file(dir, "vae.safetensors")?;
    let vae_kind = detect_vae(dir)?;
    let ucfg = match dir.join("unet_config.json") {
        p if p.is_file() => UNetConfig::from_json(&read_text(&p)?)?,
        _ => default_unet(vae_kind),
    };
    let scfg = match dir.join("scheduler_config.json") {
        p if p.is_file() => SchedConfig::from_json(&read_text(&p)?)?,
        _ => SchedConfig::sd_turbo(),
    };
    let sched = Schedule::new(&scfg, req.steps as usize)?;

    // ---- text ----
    progress(Progress { stage: "text", step: 0, steps: 1 });
    let t0 = Instant::now();
    let ctx = {
        let w = Weights::open(&te_file)?;
        let ccfg = ClipConfig::detect(&w, "text_model.")?;
        // SD 2.x (width 1024) pads with "!" (id 0); SD 1.x / SDXS (width 768) with the end token
        let pad = if ccfg.width == 1024 { 0 } else { 49407 };
        let tok = ClipTokenizer::from_files(&vocab, &merges, pad)?;
        let ids = tok.encode(&req.prompt);
        let enc = ClipTextEncoder::new(&w, ccfg, "text_model.")?;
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
    let noise = Philox::new(req.seed).randn(shape.iter().product());
    let mut x = sched.initial_latent(&noise, &shape)?;
    if let Some(d) = dumper.as_mut() {
        d.put("noise", &Tensor::new(shape.to_vec(), noise.clone())?)?;
        d.put("text_context", &ctx)?;
        d.put("latent_init", &x)?;
    }
    drop(noise);

    // ---- unet ----
    let t1 = Instant::now();
    {
        let w = Weights::open(&unet_file)?;
        let unet = UNet::load(&w, ucfg.clone())?;
        let n = sched.steps();
        for k in 0..n {
            check_cancel(cancel)?;
            progress(Progress { stage: "unet", step: k as u32, steps: n as u32 });
            let ts = Instant::now();
            let inp = sched.scale_input(&x, k);
            let eps = unet.forward(&inp, sched.timesteps[k] as f32, &ctx, cancel, &|_| {})?;
            drop(inp);
            if let Some(d) = dumper.as_mut() {
                d.put(&format!("unet_out_{k}"), &eps)?;
            }
            sched.step(&mut x, &eps, k)?;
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
        let w = Weights::open(&vae_file)?;
        let img = match vae_kind {
            VaeKind::Full => {
                let vae = Vae::load(&w)?;
                vae.decode(&x, &|_| {}, cancel)?
            }
            VaeKind::Tiny => {
                let tcfg = match dir.join("vae_config.json") {
                    p if p.is_file() => TaesdConfig::from_json(&read_text(&p)?)?,
                    _ => TaesdConfig::sdxs(),
                };
                let tiny = Taesd::load(&w, tcfg)?;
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
        d.finish(req, &sched)?;
    }
    rep.total_s = t_all.elapsed().as_secs_f64();
    rep.peak_mb = peak_resident_bytes() as f64 / 1048576.0;
    if diag_on() {
        eprintln!(
            "[imagegen] text {:.2}s, unet {:.2}s ({} steps: {:?}), vae {:.2}s, total {:.2}s, peak resident {:.0} MiB",
            rep.text_s,
            rep.unet_s,
            sched.steps(),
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
        GenRequest { prompt: "x".into(), negative_prompt: None, width: w, height: h, steps, seed: 1, guidance: 0.0 }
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
        let r = GenRequest { prompt, negative_prompt: None, width: w, height: h, steps, seed, guidance: 0.0 };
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
