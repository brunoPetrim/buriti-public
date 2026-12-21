//! SDXL-family support of the image engine (SDXL-Lightning first): everything a Stable Diffusion XL folder needs that the SD 1.x / 2.x
//! path does not have. The old path (`pipeline::run_inner` for SD-Turbo, SDXS and LCM) is NOT touched by this file: a folder whose
//! `unet_config.json` says `addition_embed_type: "text_time"` is handed here by one line of `pipeline.rs`, everything else keeps its code.
//!
//! What is SDXL-specific (diffusers `StableDiffusionXLPipeline`, read from its source, never from memory of the behaviour):
//! * TWO text encoders. `text_encoder` (CLIP-L, 768, 12 layers, quick GELU) and `text_encoder_2` (OpenCLIP-bigG, 1280, 32 layers, GELU)
//!   both give the PENULTIMATE hidden state (`ClipTextEncoder::encode_xl`), concatenated on the feature axis (768 + 1280 = 2048, CLIP-L
//!   first) as the cross-attention context. The pooled output of the second one (`text_projection` of the end-token row) goes to the
//!   UNet's `add_embedding`. Both use the same `vocab.json`/`merges.txt` (identical files in the repository: same git blob ids); they
//!   differ in the pad id: CLIP-L pads with the end token (49407), bigG with "!" (0).
//! * The six size ids (`original_size`, `crops_coords_top_left`, `target_size`) as the UNet's added conditioning (`unet.rs`).
//! * The VAE scaling factor is 0.13025 (read from `vae_config.json`; SD uses 0.18215). The SDXL VAE overflows in fp16 ACTIVATIONS; this
//!   engine computes every activation in f32 and only reads the weights as f16, so the problem does not exist here and the float path is
//!   exact (no `force_upcast` switch is needed).
//! * Distilled checkpoints (SDXL-Lightning) are drawn with the Euler scheduler and `trailing` spacing, guidance 0 (one UNet pass per
//!   step). The repository of the base model ships `timestep_spacing: "leading"`; the model card of Lightning requires `trailing`, so
//!   this path forces it. The 1-step checkpoint predicts the clean latent (`prediction_type: "sample"`, `sched.rs`).
//! * SDXL-Turbo (1 to 4 steps, guidance 0, 512 pixels) is the one exception: its `scheduler_config.json` says
//!   `EulerAncestralDiscreteScheduler`, so a folder with [`TURBO_SCHED`] adds fresh Philox noise between the steps.
//! * Sizes are multiples of 64 as everywhere; SDXL is meant for 1024 pixels.
//!
//! The folder is flat, as for the other models: `unet.safetensors`, `text_encoder.safetensors`, `text_encoder_2.safetensors`,
//! `vae.safetensors`, `vocab.json`, `merges.txt`, `unet_config.json`, `vae_config.json`, `scheduler_config.json`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::clip::{ClipConfig, ClipTextEncoder};
use super::clip_tokenizer::{ClipTokenizer, EOS_ID};
use super::noise::Philox;
use super::ops::{self, Tensor};
use super::pipeline::{peak_resident_bytes, Dump, Report};
use super::sched::{Prediction, SchedConfig, Schedule, Spacing};
use super::unet::{Added, UNet, UNetConfig};
use super::vae::{Vae, VaeConfig, SCALING_FACTOR};
use super::weights::Weights;
use super::{GenRequest, GenResult, Progress};

/// Test-only planted defects (`BURITI_PLANT_A20_SDXL=<n>`): 1 the added embedding is not added to the time embedding, 2 the time part
/// comes before the text part in `add_embeds`, 3 the six size ids are in the wrong order, 4 the added embedding joins after the SiLU,
/// 5 the text encoders give the last hidden state, 6 the penultimate state gets the final layer norm, 7 the pooled row is the last
/// position instead of the end token, 8 no `text_projection`, 9 the two encoders are concatenated in the wrong order, 10 bigG pads with
/// the end token, 11 the 1-step x0 prediction is stepped like an epsilon, 12 `leading` spacing instead of `trailing`, 13 the VAE scale
/// of the config is ignored, 14 the target size is written height-first. Never true outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A20_SDXL").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Test-only planted defects of the SDXL-Turbo sampler (`BURITI_PLANT_A31_TURBO=<n>`): 1 a Turbo folder is drawn with plain Euler,
/// 2 `sigma_up` is `sigma_to`, 3 the Euler part goes to `sigma_to` instead of `sigma_down`, 4 no fresh noise is added, 5 the initial
/// noise is used again instead of a fresh draw, 6 the fresh noise is scaled by `sigma_to`. Never true outside tests.
#[cfg(test)]
pub(crate) fn plant_turbo(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A31_TURBO").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant_turbo(_n: u32) -> bool {
    false
}

/// The scheduler file of an SDXL-Turbo folder, and what makes the folder a Turbo folder: it is drawn with the Euler ANCESTRAL sampler
/// (fresh noise between the steps), `trailing` spacing. The catalog saves the SDXL base `scheduler_config.json` under this name: its
/// betas, training steps and prediction type are those of `stabilityai/sdxl-turbo`; the sampler class and the spacing come from here.
pub(crate) const TURBO_SCHED: &str = "scheduler_turbo.json";

/// The files of one SDXL model folder.
pub(crate) struct Files<'a> {
    pub dir: &'a Path,
    pub vocab: &'a Path,
    pub merges: &'a Path,
    /// `text_encoder.safetensors` (CLIP-L)
    pub te: &'a Path,
    pub unet: &'a Path,
    /// the full decoder
    pub vae: &'a Path,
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

/// The six numbers of the size conditioning for a picture of `width` x `height`: `original_size` (the same as the picture, as diffusers
/// does when none is given), `crops_coords_top_left` (0, 0) and `target_size`; each pair is (height, width).
pub fn time_ids(width: u32, height: u32) -> [f32; 6] {
    let (w, h) = (width as f32, height as f32);
    if plant(14) {
        return [h, w, 0.0, 0.0, w, h];
    }
    [h, w, 0.0, 0.0, h, w]
}

/// Joins two `[1, T, a]` and `[1, T, b]` hidden states into `[1, T, a + b]`, the FIRST one in front (CLIP-L, then bigG).
pub fn concat_features(first: &Tensor, second: &Tensor) -> Result<Tensor, String> {
    if first.shape.len() != 3 || second.shape.len() != 3 || first.shape[0] != 1 || second.shape[0] != 1 || first.shape[1] != second.shape[1] {
        return Err(format!("cannot join the text features {:?} and {:?}", first.shape, second.shape));
    }
    let (a, b) = if plant(9) { (second, first) } else { (first, second) };
    let (t, da, db) = (a.shape[1], a.shape[2], b.shape[2]);
    let mut data = Vec::with_capacity(t * (da + db));
    for r in 0..t {
        data.extend_from_slice(&a.data[r * da..(r + 1) * da]);
        data.extend_from_slice(&b.data[r * db..(r + 1) * db]);
    }
    Tensor::new(vec![1, t, da + db], data)
}

/// The scheduler of a distilled SDXL model: the folder's `scheduler_config.json` with the spacing forced to `trailing`.
pub fn distilled_sched(cfg: SchedConfig) -> SchedConfig {
    SchedConfig { spacing: if plant(12) { Spacing::Leading } else { Spacing::Trailing }, ..cfg }
}

/// `scaling_factor` of a diffusers `vae/config.json` (a config without it keeps the SD value). A value within 1e-7 of the SD constant IS
/// the constant, so the SD-Turbo, SDXS and LCM folders decode with exactly the number they always used.
pub fn parse_scaling(text: &str) -> Result<f32, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("vae config is not valid JSON: {e}"))?;
    if plant(13) {
        return Ok(SCALING_FACTOR);
    }
    match v.get("scaling_factor") {
        None | Some(serde_json::Value::Null) => Ok(SCALING_FACTOR),
        Some(x) => match x.as_f64() {
            Some(s) if s.is_finite() && s > 0.0 => Ok(if (s - SCALING_FACTOR as f64).abs() < 1e-7 { SCALING_FACTOR } else { s as f32 }),
            _ => Err("vae config: scaling_factor must be a positive number".into()),
        },
    }
}

/// The latent scaling factor of the folder (`vae_config.json`, or the SD constant when the folder has none).
pub fn vae_scaling(dir: &Path) -> Result<f32, String> {
    let p = dir.join("vae_config.json");
    if p.is_file() {
        parse_scaling(&read_text(&p)?)
    } else {
        Ok(SCALING_FACTOR)
    }
}

/// Encodes the prompt with both encoders: the context `[1, 77, 2048]` and the pooled embedding `[1, 1, 1280]`. Each encoder and its
/// weights are released before the next one is opened.
pub(crate) fn encode_prompt(f: &Files, te2: &Path, prompt: &str, cancel: &AtomicBool) -> Result<(Tensor, Tensor), String> {
    let first = {
        let loading = super::loadclock::span();
        let w = Weights::open(f.te)?;
        let cfg = ClipConfig::detect(&w, "text_model.")?;
        // CLIP-L pads with the end token (tokenizer/special_tokens_map.json: pad_token "<|endoftext|>")
        let tok = ClipTokenizer::from_files(f.vocab, f.merges, EOS_ID)?;
        let ids = tok.encode(prompt);
        let enc = ClipTextEncoder::new(&w, cfg, "text_model.")?;
        drop(loading);
        check_cancel(cancel)?;
        enc.encode_xl(&ids, 0, None)?.0
    };
    check_cancel(cancel)?;
    let (second, pooled) = {
        let loading = super::loadclock::span();
        let w = Weights::open(te2)?;
        if !w.has("text_projection.weight") {
            return Err("text_encoder_2 has no text_projection.weight (the OpenCLIP-bigG encoder with its projection is needed)".into());
        }
        let cfg = ClipConfig::detect(&w, "text_model.")?;
        // OpenCLIP-bigG pads with "!" (id 0; tokenizer_2/special_tokens_map.json: pad_token "!")
        let tok = ClipTokenizer::from_files(f.vocab, f.merges, if plant(10) { EOS_ID } else { 0 })?;
        let ids = tok.encode(prompt);
        let eos = ClipTokenizer::eos_index(&ids);
        let enc = ClipTextEncoder::new(&w, cfg, "text_model.")?;
        drop(loading);
        let (h, p) = enc.encode_xl(&ids, eos, Some("text_projection.weight"))?;
        (h, p.ok_or("no pooled embedding")?)
    };
    Ok((concat_features(&first, &second)?, pooled))
}

/// One picture with an SDXL folder: text (two encoders) -> Philox noise -> Euler steps of the UNet with the added conditioning -> the
/// full VAE decoder. Everything is released as soon as it is not needed (the encoders after the prompt, the UNet before the decoder).
pub(crate) fn run_sdxl(
    f: &Files,
    ucfg: &UNetConfig,
    req: &GenRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(Progress),
    mut dump: Option<&mut Dump>,
    t_all: Instant,
) -> Result<(GenResult, Report), String> {
    let mut rep = Report::default();
    let te2 = f.dir.join("text_encoder_2.safetensors");
    if !te2.is_file() {
        return Err("the model folder has no text_encoder_2.safetensors".into());
    }
    let turbo = f.dir.join(TURBO_SCHED);
    let ancestral = turbo.is_file() && !plant_turbo(1);
    let sched_file = if turbo.is_file() { turbo } else { f.dir.join("scheduler_config.json") };
    let scfg = match sched_file {
        p if p.is_file() => SchedConfig::from_json(&read_text(&p)?)?,
        _ => SchedConfig::sd_turbo(),
    };
    let sched = Schedule::new(&distilled_sched(scfg), req.steps as usize)?;
    if ancestral && sched.prediction != Prediction::Epsilon {
        return Err("the ancestral sampler takes a model that predicts the noise".into());
    }

    // ---- text ----
    progress(Progress { stage: "text", step: 0, steps: 1 });
    let t0 = Instant::now();
    let (ctx, pooled) = encode_prompt(f, &te2, &req.prompt, cancel)?;
    if ctx.shape.len() != 3 || ctx.shape[2] != ucfg.cross_dim {
        return Err(format!("the text encoders give {} features but the UNet takes {}", ctx.shape.last().copied().unwrap_or(0), ucfg.cross_dim));
    }
    rep.text_s = t0.elapsed().as_secs_f64();
    progress(Progress { stage: "text", step: 1, steps: 1 });
    check_cancel(cancel)?;

    // ---- noise ----
    let (lh, lw) = ((req.height / 8) as usize, (req.width / 8) as usize);
    let shape = [1usize, ucfg.in_channels, lh, lw];
    let mut rng = Philox::new(req.seed);
    let noise = rng.randn(shape.iter().product());
    let mut x = sched.initial_latent(&noise, &shape)?;
    if let Some(d) = dump.as_deref_mut() {
        d.put("noise", &Tensor::new(shape.to_vec(), noise.clone())?)?;
        d.put("text_context", &ctx)?;
        d.put("pooled", &pooled)?;
        d.put("latent_init", &x)?;
    }
    // only the planted defect 5 keeps the initial noise
    let reused = if plant_turbo(5) { noise.clone() } else { Vec::new() };
    drop(noise);

    // ---- unet ----
    let t1 = Instant::now();
    {
        let ids = time_ids(req.width, req.height);
        let added = Added { text_embeds: &pooled.data, time_ids: &ids };
        let loading = super::loadclock::span();
        let w = Weights::open(f.unet)?;
        let unet = UNet::load(&w, ucfg.clone())?;
        drop(loading);
        let n = req.steps as usize;
        for k in 0..n {
            check_cancel(cancel)?;
            progress(Progress { stage: "unet", step: k as u32, steps: n as u32 });
            let ts = Instant::now();
            let inp = sched.scale_input(&x, k);
            let out = unet.forward_full(&inp, sched.timesteps[k] as f32, &ctx, None, Some(&added), cancel, &|_| {})?;
            if let Some(d) = dump.as_deref_mut() {
                d.put(&format!("unet_out_{k}"), &out)?;
            }
            if ancestral {
                // the fresh noise of step k is the next draw of the generator (Philox offset k + 1); the last step has none
                let fresh = if k + 1 < n { Some(rng.randn(x.data.len())) } else { None };
                let fresh = fresh.map(|z| if plant_turbo(5) { reused.clone() } else { z });
                if let (Some(d), Some(z)) = (dump.as_deref_mut(), &fresh) {
                    d.put(&format!("noise_step_{k}"), &Tensor::new(x.shape.clone(), z.clone())?)?;
                }
                sched.step_ancestral(&mut x, &out, k, fresh.as_deref())?;
                if let Some(d) = dump.as_deref_mut() {
                    d.put(&format!("latent_after_{k}"), &x)?;
                }
            } else {
                sched.step(&mut x, &out, k)?;
            }
            rep.unet_step_s.push(ts.elapsed().as_secs_f64());
        }
        progress(Progress { stage: "unet", step: n as u32, steps: n as u32 });
        // the UNet weights are unmapped here
    }
    drop(ctx);
    rep.unet_s = t1.elapsed().as_secs_f64();
    if let Some(d) = dump.as_deref_mut() {
        d.put("latent_final", &x)?;
    }

    // ---- vae ----
    progress(Progress { stage: "vae", step: 0, steps: 1 });
    let t2 = Instant::now();
    let img = {
        let loading = super::loadclock::span();
        let w = Weights::open(f.vae)?;
        let vae = Vae::load_config(&w, VaeConfig { scaling: vae_scaling(f.dir)?, ..Default::default() })?;
        drop(loading);
        match std::env::var("BURITI_IMG_VAE_TILE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|t| *t >= 16) {
            // an opt-in for a machine that is short of memory at 1024 pixels: tiles of that many latent pixels, 8 shared (seams are possible)
            Some(tile) => vae.decode_tiled(&x, tile, 8, &|_| {}, cancel)?,
            None => vae.decode(&x, &|_| {}, cancel)?,
        }
    };
    rep.vae_s = t2.elapsed().as_secs_f64();
    progress(Progress { stage: "vae", step: 1, steps: 1 });
    if img.width != req.width as usize || img.height != req.height as usize || img.rgb.len() != img.width * img.height * 3 {
        return Err("the decoded picture has an unexpected size".into());
    }
    if let Some(d) = dump.as_deref() {
        d.finish(req, &sched.timesteps, &sched.sigmas, sched.init_sigma)?;
    }
    rep.total_s = t_all.elapsed().as_secs_f64();
    rep.peak_mb = peak_resident_bytes() as f64 / 1048576.0;
    if std::env::var("BURITI_DIAG").map(|v| v == "1").unwrap_or(false) {
        eprintln!(
            "[imagegen] sdxl text {:.2}s, unet {:.2}s ({} steps: {:?}), vae {:.2}s, total {:.2}s, peak resident {:.0} MiB",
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
#[path = "sdxl_tests.rs"]
mod tests;
