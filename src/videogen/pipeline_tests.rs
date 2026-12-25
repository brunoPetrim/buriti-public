//! Tests of the video pipeline with FAKE components (no model, no files): the memory order of the three parts, the sampling loop with
//! guidance and with a starting picture, the per-frame timesteps, the cancel at every step, the checks of the request and of what the
//! components return. Planted defects (`BURITI_PLANT_A23_VIDEO=<n>`, see `videogen::plant`): 30 = the text encoder stays loaded, 31 = no
//! unconditional pass, 32 = the conditioned frame gets the same timestep as the others, 33 = no cancel check inside the loop, 34 = the
//! number of decoded frames is not checked.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use super::{
    pipeline::{Denoiser, Loader, Pipeline, TextEmbedding, TextEncoder, VaeDecoder},
    sampler::{self, LatentDims},
    GenRequest, Progress, VideoBackend,
};

type Log = Arc<Mutex<Vec<String>>>;

#[derive(Clone)]
struct Calls {
    /// (per-frame timesteps, tokens of the text) of every DiT forward
    dit: Arc<Mutex<Vec<(Vec<f32>, usize)>>>,
    decoded: Arc<Mutex<Option<(Vec<f32>, LatentDims)>>>,
}

struct FakeLoader {
    log: Log,
    calls: Calls,
    vel_cond: f32,
    vel_uncond: f32,
    /// set the cancel flag inside the n-th forward (1-based)
    cancel_at: Option<usize>,
    extra_frame: bool,
    z_const: f32,
    bad_len: bool,
}

struct Enc(Log);
struct Dit {
    log: Log,
    calls: Calls,
    vel_cond: f32,
    vel_uncond: f32,
    cancel_at: Option<usize>,
    bad_len: bool,
}
struct Vae {
    log: Log,
    calls: Calls,
    extra_frame: bool,
    z_const: f32,
}

impl Drop for Enc {
    fn drop(&mut self) {
        self.0.lock().unwrap().push("text_drop".into());
    }
}
impl Drop for Dit {
    fn drop(&mut self) {
        self.log.lock().unwrap().push("dit_drop".into());
    }
}
impl Drop for Vae {
    fn drop(&mut self) {
        self.log.lock().unwrap().push("vae_drop".into());
    }
}

impl TextEncoder for Enc {
    fn encode(&self, prompt: &str, _cancel: &AtomicBool) -> Result<TextEmbedding, String> {
        self.0.lock().unwrap().push(format!("encode:{prompt}"));
        let tokens = prompt.len() + 1;
        Ok(TextEmbedding { data: vec![0.0; tokens * 4], tokens, dim: 4 })
    }
}

impl Denoiser for Dit {
    fn forward(&self, latent: &[f32], _dims: LatentDims, frame_t: &[f32], text: &TextEmbedding, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        let n = {
            let mut c = self.calls.dit.lock().unwrap();
            c.push((frame_t.to_vec(), text.tokens));
            c.len()
        };
        if self.cancel_at == Some(n) {
            cancel.store(true, Ordering::SeqCst);
        }
        // the unconditional text (the empty negative prompt) has exactly one token in this fake
        // (the empty prompt has one token; the negative prompt "blurry" of the guidance test has seven)
        let v = if text.tokens == 1 || text.tokens == 7 { self.vel_uncond } else { self.vel_cond };
        let len = if self.bad_len { latent.len() + 1 } else { latent.len() };
        Ok(vec![v; len])
    }
}

impl VaeDecoder for Vae {
    fn decode(&self, latent: &[f32], dims: LatentDims, _cancel: &AtomicBool, progress: &dyn Fn(u32, u32)) -> Result<Vec<Vec<u8>>, String> {
        self.log.lock().unwrap().push("vae_decode".into());
        *self.calls.decoded.lock().unwrap() = Some((latent.to_vec(), dims));
        for i in 0..dims.f as u32 {
            progress(i + 1, dims.f as u32);
        }
        let frames = 4 * (dims.f - 1) + 1;
        let (w, h) = (dims.w * 16, dims.h * 16);
        Ok((0..frames + usize::from(self.extra_frame)).map(|i| vec![i as u8; w * h * 3]).collect())
    }
    fn encode_image(&self, _rgb: &[u8], _w: u32, _h: u32, dims: LatentDims, _cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        self.log.lock().unwrap().push("vae_encode".into());
        Ok(vec![self.z_const; dims.len()])
    }
}

impl Loader for FakeLoader {
    fn text_encoder(&self, _dir: &Path) -> Result<Box<dyn TextEncoder>, String> {
        self.log.lock().unwrap().push("text_load".into());
        Ok(Box::new(Enc(self.log.clone())))
    }
    fn denoiser(&self, _dir: &Path) -> Result<Box<dyn Denoiser>, String> {
        self.log.lock().unwrap().push("dit_load".into());
        Ok(Box::new(Dit { log: self.log.clone(), calls: self.calls.clone(), vel_cond: self.vel_cond, vel_uncond: self.vel_uncond, cancel_at: self.cancel_at, bad_len: self.bad_len }))
    }
    fn vae(&self, _dir: &Path) -> Result<Box<dyn VaeDecoder>, String> {
        self.log.lock().unwrap().push("vae_load".into());
        Ok(Box::new(Vae { log: self.log.clone(), calls: self.calls.clone(), extra_frame: self.extra_frame, z_const: self.z_const }))
    }
}

fn rig(vel_cond: f32, vel_uncond: f32) -> (Pipeline<FakeLoader>, Log, Calls) {
    let log: Log = Arc::new(Mutex::new(vec![]));
    let calls = Calls { dit: Arc::new(Mutex::new(vec![])), decoded: Arc::new(Mutex::new(None)) };
    let l = FakeLoader { log: log.clone(), calls: calls.clone(), vel_cond, vel_uncond, cancel_at: None, extra_frame: false, z_const: 9.0, bad_len: false };
    (Pipeline::new(l), log, calls)
}

fn req(guidance: f32, steps: u32) -> GenRequest {
    GenRequest { prompt: "a red house".into(), negative_prompt: None, width: 64, height: 32, frames: 9, steps, seed: 5, guidance, shift: 5.0, fps: 8, first_frame: None, sampler: Default::default() }
}

fn dims() -> LatentDims {
    LatentDims { c: 48, f: 3, h: 2, w: 4 }
}

fn run(p: &Pipeline<FakeLoader>, r: &GenRequest, cancel: &AtomicBool) -> Result<super::GenResult, String> {
    p.generate(Path::new("x"), r, cancel, &|_| {})
}

fn events(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// Fails with `=30` (the text encoder is still loaded when the DiT loads).
#[test]
fn the_three_parts_are_loaded_one_at_a_time_and_freed_in_order() {
    let (p, log, _) = rig(1.0, 1.0);
    run(&p, &req(1.0, 3), &AtomicBool::new(false)).unwrap();
    assert_eq!(events(&log), ["text_load", "encode:a red house", "text_drop", "dit_load", "dit_drop", "vae_load", "vae_decode", "vae_drop"]);
}

/// Fails with `=31` (no unconditional pass) and `=34` is covered below.
#[test]
fn without_guidance_one_forward_per_step_and_the_latent_ends_at_noise_minus_the_velocity() {
    let (p, log, calls) = rig(1.0, 1.0);
    let r = run(&p, &req(1.0, 4), &AtomicBool::new(false)).unwrap();
    assert_eq!((r.frames.len(), r.width, r.height, r.fps), (9, 64, 32, 8));
    assert_eq!(calls.dit.lock().unwrap().len(), 4, "one forward per step");
    assert_eq!(events(&log).iter().filter(|e| e.starts_with("encode:")).count(), 1, "the negative prompt is not read without guidance");
    let (lat, d) = calls.decoded.lock().unwrap().clone().unwrap();
    assert_eq!(d, dims());
    let noise = sampler::initial_noise(5, dims());
    for (a, n) in lat.iter().zip(&noise) {
        assert!((a - (n - 1.0)).abs() < 1e-4, "{a} vs {}", n - 1.0);
    }
}

#[test]
fn with_guidance_two_forwards_per_step_and_the_velocity_is_uncond_plus_g_times_the_difference() {
    let (p, log, calls) = rig(2.0, 1.0);
    let mut r = req(5.0, 3);
    r.negative_prompt = Some("blurry".into());
    run(&p, &r, &AtomicBool::new(false)).unwrap();
    let ev = events(&log);
    assert!(ev.contains(&"encode:a red house".to_string()) && ev.contains(&"encode:blurry".to_string()), "{ev:?}");
    assert_eq!(calls.dit.lock().unwrap().len(), 6, "two forwards per step");
    let (lat, _) = calls.decoded.lock().unwrap().clone().unwrap();
    // v = 1 + 5 * (2 - 1) = 6 at every step, and the sigma steps add up to -1: noise - 6
    let noise = sampler::initial_noise(5, dims());
    for (a, n) in lat.iter().zip(&noise) {
        assert!((a - (n - 6.0)).abs() < 1e-3, "{a} vs {}", n - 6.0);
    }
}

/// Fails with `=32` (the conditioned frame gets the timestep of the others).
#[test]
fn a_starting_picture_is_encoded_first_kept_on_frame_zero_and_given_timestep_zero() {
    let (p, log, calls) = rig(1.0, 1.0);
    let mut r = req(1.0, 3);
    r.first_frame = Some(vec![0u8; 64 * 32 * 3]);
    run(&p, &r, &AtomicBool::new(false)).unwrap();
    assert_eq!(events(&log), ["text_load", "encode:a red house", "text_drop", "vae_load", "vae_encode", "vae_drop", "dit_load", "dit_drop", "vae_load", "vae_decode", "vae_drop"]);
    let sig = sampler::sigmas(3, 5.0);
    for (i, (ft, _)) in calls.dit.lock().unwrap().iter().enumerate() {
        assert_eq!(ft.len(), 3);
        assert_eq!(ft[0], 0.0, "step {i}: the picture frame is seen as clean");
        assert_eq!(ft[1], sampler::timestep_of(sig[i]));
        assert_eq!(ft[2], sampler::timestep_of(sig[i]));
    }
    let (lat, d) = calls.decoded.lock().unwrap().clone().unwrap();
    let noise = sampler::initial_noise(5, dims());
    for c in 0..d.c {
        for y in 0..d.h {
            for x in 0..d.w {
                assert_eq!(lat[d.index(c, 0, y, x)], 9.0, "frame 0 is the encoded picture");
                let i = d.index(c, 1, y, x);
                assert!((lat[i] - (noise[i] - 1.0)).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn without_a_picture_every_frame_sees_the_same_timestep() {
    let (p, _, calls) = rig(1.0, 1.0);
    run(&p, &req(1.0, 2), &AtomicBool::new(false)).unwrap();
    let sig = sampler::sigmas(2, 5.0);
    for (i, (ft, _)) in calls.dit.lock().unwrap().iter().enumerate() {
        assert_eq!(ft, &vec![sampler::timestep_of(sig[i]); 3]);
    }
}

/// UniPC is opt-in: the model sees the UniPC timesteps (first one 999, from sigma 0.999), one forward per step, a finite latent; the
/// default request still takes the Euler path (first timestep 1000).
#[test]
fn the_unipc_sampler_is_selected_by_the_request_and_euler_stays_the_default() {
    let (p, _, calls) = rig(1.0, 1.0);
    let mut r = req(1.0, 4);
    r.sampler = super::unipc::SamplerKind::UniPc;
    run(&p, &r, &AtomicBool::new(false)).unwrap();
    let ts: Vec<f32> = calls.dit.lock().unwrap().iter().map(|(ft, _)| ft[0]).collect();
    let want: Vec<f32> = super::unipc::unipc_sigmas(4, 5.0)[..4].iter().map(|&s| super::unipc::unipc_timestep(s)).collect();
    assert_eq!(ts, want);
    assert_eq!(ts[0], 999.0);
    let (lat, _) = calls.decoded.lock().unwrap().clone().unwrap();
    assert!(lat.iter().all(|v| v.is_finite()));

    let (p2, _, calls2) = rig(1.0, 1.0);
    run(&p2, &req(1.0, 4), &AtomicBool::new(false)).unwrap();
    assert_eq!(calls2.dit.lock().unwrap()[0].0[0], 1000.0, "the default is Euler, from sigma 1");
}

/// Fails with `=33` (the loop never looks at the cancel flag).
#[test]
fn a_cancel_stops_the_loop_at_once_and_the_decoder_is_never_loaded() {
    let log: Log = Arc::new(Mutex::new(vec![]));
    let calls = Calls { dit: Arc::new(Mutex::new(vec![])), decoded: Arc::new(Mutex::new(None)) };
    let l = FakeLoader { log: log.clone(), calls: calls.clone(), vel_cond: 1.0, vel_uncond: 1.0, cancel_at: Some(2), extra_frame: false, z_const: 0.0, bad_len: false };
    let p = Pipeline::new(l);
    let cancel = AtomicBool::new(false);
    let e = run(&p, &req(1.0, 5), &cancel).unwrap_err();
    assert_eq!(e, "cancelled");
    assert_eq!(calls.dit.lock().unwrap().len(), 2, "no step after the one that was running");
    assert!(!events(&log).contains(&"vae_load".to_string()));
    assert!(events(&log).contains(&"dit_drop".to_string()), "the DiT is freed on a cancel too");
}

#[test]
fn a_flag_already_set_stops_before_anything_is_loaded_into_the_loop() {
    let (p, log, calls) = rig(1.0, 1.0);
    let cancel = AtomicBool::new(true);
    assert_eq!(run(&p, &req(1.0, 3), &cancel).unwrap_err(), "cancelled");
    assert!(calls.dit.lock().unwrap().is_empty());
    assert!(!events(&log).contains(&"dit_load".to_string()));
}

#[test]
fn bad_requests_are_refused_before_anything_loads() {
    let (p, log, _) = rig(1.0, 1.0);
    let c = AtomicBool::new(false);
    let mut r = req(1.0, 2);
    r.width = 40;
    assert!(run(&p, &r, &c).unwrap_err().contains("multiple of 32"));
    let mut r = req(1.0, 2);
    r.frames = 10;
    assert!(run(&p, &r, &c).unwrap_err().contains("4k+1"));
    let mut r = req(1.0, 0);
    r.steps = 0;
    assert!(run(&p, &r, &c).is_err());
    assert!(events(&log).is_empty(), "nothing was loaded: {:?}", events(&log));
}

#[test]
fn non_finite_numbers_and_wrong_sized_results_are_errors_not_pictures() {
    let (p, _, _) = rig(f32::NAN, 1.0);
    assert!(run(&p, &req(1.0, 2), &AtomicBool::new(false)).unwrap_err().contains("not finite"));
    let log: Log = Arc::new(Mutex::new(vec![]));
    let calls = Calls { dit: Arc::new(Mutex::new(vec![])), decoded: Arc::new(Mutex::new(None)) };
    let l = FakeLoader { log, calls, vel_cond: 1.0, vel_uncond: 1.0, cancel_at: None, extra_frame: false, z_const: 0.0, bad_len: true };
    assert!(run(&Pipeline::new(l), &req(1.0, 2), &AtomicBool::new(false)).unwrap_err().contains("wrong size"));
}

/// Fails with `=34` (a decoder that returns one frame too many is accepted).
#[test]
fn a_decoder_that_returns_the_wrong_number_of_frames_is_an_error() {
    let log: Log = Arc::new(Mutex::new(vec![]));
    let calls = Calls { dit: Arc::new(Mutex::new(vec![])), decoded: Arc::new(Mutex::new(None)) };
    let l = FakeLoader { log, calls, vel_cond: 1.0, vel_uncond: 1.0, cancel_at: None, extra_frame: true, z_const: 0.0, bad_len: false };
    assert!(run(&Pipeline::new(l), &req(1.0, 2), &AtomicBool::new(false)).unwrap_err().contains("wrong number"));
}

#[test]
fn progress_goes_text_then_every_step_then_every_latent_frame() {
    let (p, _, _) = rig(1.0, 1.0);
    let seen: Mutex<Vec<Progress>> = Mutex::new(vec![]);
    p.generate(Path::new("x"), &req(1.0, 3), &AtomicBool::new(false), &|pr| seen.lock().unwrap().push(pr)).unwrap();
    let s = seen.lock().unwrap().clone();
    let want = [("text", 0, 1), ("text", 1, 1), ("dit", 0, 3), ("dit", 1, 3), ("dit", 2, 3), ("dit", 3, 3), ("vae", 0, 3), ("vae", 1, 3), ("vae", 2, 3), ("vae", 3, 3)];
    let got: Vec<(&str, u32, u32)> = s.iter().map(|p| (p.stage, p.step, p.steps)).collect();
    assert_eq!(got, want);
}
