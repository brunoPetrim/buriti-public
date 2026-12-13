//! LCM tests: the scheduler against a naive f64 transcription of the diffusers `LCMScheduler` (written from the quoted lines of
//! `scheduling_lcm.py` v0.31.0, with its own loops), the guidance embedding against known values and a transcription of
//! `get_guidance_scale_embedding`, and the real `scheduler_config.json` of LCM-Dreamshaper-v7. Planted defects: `BURITI_PLANT_LCM1=1..8`
//! (see `lcm.rs`; 5 is in the UNet and is caught by `unet_tests.rs`), each must fail at least one test here.

use super::*;
use crate::imagegen::noise::Philox;

const REAL_CONFIG: &str = r#"{
  "_class_name": "LCMScheduler", "_diffusers_version": "0.22.0.dev0", "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085,
  "clip_sample": false, "clip_sample_range": 1.0, "dynamic_thresholding_ratio": 0.995, "num_train_timesteps": 1000, "original_inference_steps": 50,
  "prediction_type": "epsilon", "rescale_betas_zero_snr": false, "sample_max_value": 1.0, "set_alpha_to_one": true, "steps_offset": 1,
  "thresholding": false, "timestep_spacing": "leading", "trained_betas": null
}"#;

// ---------------------------------------------------------------------------------------------------------------------
// the naive transcription of diffusers' LCMScheduler (f64, one function per Python function)

/// `torch.linspace(beta_start**0.5, beta_end**0.5, n) ** 2`, then `cumprod(1 - betas)`.
fn naive_alphas_cumprod() -> Vec<f64> {
    let n = 1000usize;
    let (a, b) = (0.00085f64.powf(0.5), 0.012f64.powf(0.5));
    let mut out = Vec::new();
    let mut prod = 1.0f64;
    for i in 0..n {
        let beta = (a + (b - a) * i as f64 / (n - 1) as f64).powi(2);
        prod *= 1.0 - beta;
        out.push(prod);
    }
    out
}

/// `set_timesteps(num_inference_steps)` with `original_inference_steps = 50`: the origin list `range(1, 51) * 20 - 1`, reversed, taken at
/// `floor(linspace(0, 50, n, endpoint=False))`; the indices are computed here with integer arithmetic `i * 50 / n` (the formula of
/// stable-diffusion.cpp's `LCMScheduler`), which the engine does with numpy's float arithmetic: they must agree for every n.
fn naive_timesteps(n: usize) -> Vec<usize> {
    let origin: Vec<usize> = (1..=50usize).map(|i| i * 20 - 1).rev().collect();
    (0..n).map(|i| origin[i * 50 / n]).collect()
}

/// `step()` for epsilon prediction, returns `prev_sample` (and the finished sample at the last step).
fn naive_step(ts: &[usize], k: usize, sample: &[f64], eps: &[f64], noise: &[f64]) -> Vec<f64> {
    let ac = naive_alphas_cumprod();
    let t = ts[k];
    let prev_t = if k + 1 < ts.len() { ts[k + 1] } else { t };
    let (alpha_prod_t, alpha_prod_t_prev) = (ac[t], ac[prev_t]);
    let (beta_prod_t, beta_prod_t_prev) = (1.0 - alpha_prod_t, 1.0 - alpha_prod_t_prev);
    // get_scalings_for_boundary_condition_discrete
    let sigma_data = 0.5f64;
    let scaled_timestep = t as f64 * 10.0;
    let c_skip = sigma_data.powi(2) / (scaled_timestep.powi(2) + sigma_data.powi(2));
    let c_out = scaled_timestep / (scaled_timestep.powi(2) + sigma_data.powi(2)).powf(0.5);
    sample
        .iter()
        .zip(eps)
        .zip(noise)
        .map(|((&x, &e), &z)| {
            let predicted_original_sample = (x - beta_prod_t.sqrt() * e) / alpha_prod_t.sqrt();
            let denoised = c_out * predicted_original_sample + c_skip * x;
            if k != ts.len() - 1 {
                alpha_prod_t_prev.sqrt() * denoised + beta_prod_t_prev.sqrt() * z
            } else {
                denoised
            }
        })
        .collect()
}

/// `get_guidance_scale_embedding(w, embedding_dim)` with `w = guidance - 1`, written with explicit loops.
fn naive_guidance_embedding(guidance: f64, dim: usize) -> Vec<f64> {
    let w = (guidance - 1.0) * 1000.0;
    let half = dim / 2;
    let emb_step = (10000f64).ln() / (half as f64 - 1.0);
    let freqs: Vec<f64> = (0..half).map(|i| (i as f64 * -emb_step).exp()).collect();
    let mut out: Vec<f64> = freqs.iter().map(|f| (w * f).sin()).collect();
    out.extend(freqs.iter().map(|f| (w * f).cos()));
    if dim % 2 == 1 {
        out.push(0.0);
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn the_real_scheduler_config_parses_and_other_ones_are_refused() {
    let c = LcmConfig::from_json(REAL_CONFIG).unwrap();
    assert_eq!(c, LcmConfig::dreamshaper_v7());
    assert_eq!(c.original_steps, 50);
    assert_eq!(c.timestep_scaling, 10.0);
    for (from, to) in [
        (r#""_class_name": "LCMScheduler""#, r#""_class_name": "EulerDiscreteScheduler""#),
        (r#""thresholding": false"#, r#""thresholding": true"#),
        (r#""clip_sample": false"#, r#""clip_sample": true"#),
        (r#""prediction_type": "epsilon""#, r#""prediction_type": "v_prediction""#),
        (r#""trained_betas": null"#, r#""trained_betas": [0.1]"#),
        (r#""original_inference_steps": 50"#, r#""original_inference_steps": 2000"#),
        (r#""rescale_betas_zero_snr": false"#, r#""rescale_betas_zero_snr": true"#),
    ] {
        assert!(REAL_CONFIG.contains(from));
        assert!(LcmConfig::from_json(&REAL_CONFIG.replace(from, to)).is_err(), "{to} must be refused");
    }
    assert!(LcmConfig::from_json("{}").is_err());
    assert!(LcmConfig::from_json("nope").is_err());
}

#[test]
fn alphas_cumprod_match_the_naive_cumprod() {
    let got = LcmConfig::dreamshaper_v7().alphas_cumprod();
    let want = naive_alphas_cumprod();
    assert_eq!(got.len(), 1000);
    for i in 0..1000 {
        assert!((got[i] - want[i]).abs() < 1e-14 * want[i].max(1e-3), "i={i}");
    }
    assert!((got[0] - 0.99915).abs() < 1e-9 && (got[999] - 0.004660).abs() < 1e-5, "{} {}", got[0], got[999]);
}

#[test]
fn timesteps_follow_diffusers_for_every_step_count() {
    let cfg = LcmConfig::dreamshaper_v7();
    // the values worked out by hand from `lcm_origin_timesteps[::-1][floor(linspace(0, 50, n, endpoint=False))]`
    for (n, want) in [
        (1usize, vec![999usize]),
        (2, vec![999, 499]),
        (3, vec![999, 679, 339]),
        (4, vec![999, 759, 499, 259]),
        (8, vec![999, 879, 759, 639, 499, 379, 259, 139]),
        (50, (1..=50usize).rev().map(|i| i * 20 - 1).collect()),
    ] {
        assert_eq!(LcmSchedule::new(&cfg, n).unwrap().timesteps, want, "n={n}");
    }
    for n in 1..=50 {
        assert_eq!(LcmSchedule::new(&cfg, n).unwrap().timesteps, naive_timesteps(n), "n={n}");
    }
    assert!(LcmSchedule::new(&cfg, 0).is_err());
    assert!(LcmSchedule::new(&cfg, 51).is_err());
}

fn model_eps(k: usize, x: &[f64]) -> Vec<f64> {
    x.iter().enumerate().map(|(i, v)| 0.45 * v * (k as f64 + 1.0).cos() + 0.2 * (i as f64 * 0.7 + k as f64).sin()).collect()
}

/// A full chain of `n` steps on a 1x4x4x4 sample with a synthetic "UNet": the f32 scheduler against the naive f64 one, noise from the
/// engine's own Philox stream (offset k + 1 for step k), noise also handed to the last step (which must ignore it).
fn chain(n: usize) -> (f64, f64) {
    let cfg = LcmConfig::dreamshaper_v7();
    let sch = LcmSchedule::new(&cfg, n).unwrap();
    let ts = naive_timesteps(n);
    let mut rng = Philox::new(7);
    let shape = vec![1usize, 4, 4, 4];
    let len = 64;
    let init = rng.randn(len);
    let noises: Vec<Vec<f32>> = (0..n).map(|_| rng.randn(len)).collect();
    let mut x = Tensor::new(shape.clone(), init.clone()).unwrap();
    let mut xr: Vec<f64> = init.iter().map(|v| *v as f64).collect();
    for k in 0..n {
        let eps_r = model_eps(k, &xr);
        let eps = Tensor::new(shape.clone(), model_eps(k, &x.data.iter().map(|v| *v as f64).collect::<Vec<_>>()).iter().map(|v| *v as f32).collect()).unwrap();
        sch.step(&mut x, &eps, k, Some(&noises[k])).unwrap();
        let nz: Vec<f64> = noises[k].iter().map(|v| *v as f64).collect();
        xr = naive_step(&ts, k, &xr, &eps_r, &nz);
    }
    let scale = xr.iter().fold(0f64, |a, v| a.max(v.abs()));
    let err = x.data.iter().zip(&xr).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
    (err, scale)
}

#[test]
fn the_scheduler_chain_matches_the_naive_diffusers_transcription() {
    for n in [1usize, 2, 4, 8] {
        let (err, scale) = chain(n);
        assert!(scale > 0.05, "n={n}: degenerate ({scale})");
        assert!(err < 3e-4 * scale.max(1.0), "n={n}: max abs error {err} against a scale of {scale}");
    }
}

/// The boundary conditions themselves, from the formula: at t = 999 `c_skip` is 2.5e-9 and `c_out` 1; the step maps a perfect epsilon
/// prediction (x = sqrt(ac) x0 + sqrt(1-ac) eps) back to x0 at the last step.
#[test]
fn a_perfect_epsilon_gives_x0_at_the_last_step_and_the_boundary_values() {
    let cfg = LcmConfig::dreamshaper_v7();
    let sch = LcmSchedule::new(&cfg, 1).unwrap();
    assert!((sch.c_skip[0] - 0.25 / (9990f64.powi(2) + 0.25)).abs() < 1e-18);
    assert!((sch.c_out[0] - 1.0).abs() < 1e-8);
    let ac = cfg.alphas_cumprod()[999];
    let x0 = [0.7f32, -1.2, 0.3, 2.0];
    let eps = [0.5f32, -0.4, 1.1, -0.9];
    let mut x = Tensor::new(vec![1, 4, 1, 1], x0.iter().zip(&eps).map(|(a, e)| (ac.sqrt() * *a as f64 + (1.0 - ac).sqrt() * *e as f64) as f32).collect()).unwrap();
    let e = Tensor::new(vec![1, 4, 1, 1], eps.to_vec()).unwrap();
    sch.step(&mut x, &e, 0, None).unwrap();
    for i in 0..4 {
        assert!((x.data[i] - x0[i]).abs() < 1e-4, "{} vs {}", x.data[i], x0[i]);
    }
}

#[test]
fn step_checks_its_inputs() {
    let sch = LcmSchedule::new(&LcmConfig::dreamshaper_v7(), 3).unwrap();
    let mut x = Tensor::zeros(&[1, 4, 2, 2]);
    let e = Tensor::zeros(&[1, 4, 2, 2]);
    let n = vec![0.5f32; 16];
    assert!(sch.step(&mut x, &e, 0, None).unwrap_err().contains("fresh noise"));
    assert!(sch.step(&mut x, &e, 1, Some(&n[..3])).unwrap_err().contains("fresh noise"));
    assert!(sch.step(&mut x, &e, 3, Some(&n)).is_err());
    assert!(sch.step(&mut x, &Tensor::zeros(&[1, 3, 2, 2]), 0, Some(&n)).is_err());
    assert!(sch.step(&mut x, &e, 0, Some(&n)).is_ok());
    assert!(sch.step(&mut x, &e, 2, None).is_ok()); // the last step takes no noise
}

#[test]
fn the_last_step_adds_no_noise_and_the_others_do() {
    let sch = LcmSchedule::new(&LcmConfig::dreamshaper_v7(), 2).unwrap();
    let e = Tensor::new(vec![1, 4, 1, 1], vec![0.1, -0.2, 0.3, 0.4]).unwrap();
    let base = Tensor::new(vec![1, 4, 1, 1], vec![1.0, -1.0, 0.5, 2.0]).unwrap();
    for k in 0..2 {
        let (mut a, mut b) = (base.clone(), base.clone());
        sch.step(&mut a, &e, k, Some(&[0.0; 4])).unwrap();
        sch.step(&mut b, &e, k, Some(&[1.0; 4])).unwrap();
        let moved = a.data.iter().zip(&b.data).any(|(p, q)| (p - q).abs() > 1e-3);
        assert_eq!(moved, k == 0, "step {k}: the noise must act on the first of two steps only");
    }
}

#[test]
fn guidance_embedding_has_the_diffusers_layout_and_values() {
    // dim 4: half = 2, frequencies [1, 1e-4], w = (8 - 1) * 1000 = 7000, layout [sin | cos]
    let e = guidance_embedding(8.0, 4);
    let want = [7000f64.sin(), 0.7f64.sin(), 7000f64.cos(), 0.7f64.cos()];
    for i in 0..4 {
        assert!((e[i] as f64 - want[i]).abs() < 1e-6, "i={i}: {} vs {}", e[i], want[i]);
    }
    let e = guidance_embedding(8.0, 256);
    assert_eq!(e.len(), 256);
    assert!((e[0] as f64 - 7000f64.sin()).abs() < 1e-6 && (e[128] as f64 - 7000f64.cos()).abs() < 1e-6);
    // the last frequency is exactly 1/10000 (half - 1, not half)
    assert!((e[127] as f64 - 0.7f64.sin()).abs() < 1e-6 && (e[255] as f64 - 0.7f64.cos()).abs() < 1e-6, "{} {}", e[127], e[255]);
    for g in [1.0f64, 2.0, 7.5, 8.0, 13.0] {
        for dim in [4usize, 8, 256] {
            let got = guidance_embedding(g, dim);
            let want = naive_guidance_embedding(g, dim);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert!((*a as f64 - b).abs() < 1e-6, "g={g} dim={dim}");
            }
        }
    }
    // guidance 1 is w = 0: sin = 0, cos = 1 everywhere
    let e1 = guidance_embedding(1.0, 8);
    assert!(e1[..4].iter().all(|v| v.abs() < 1e-7) && e1[4..].iter().all(|v| (v - 1.0).abs() < 1e-7));
}

/// A real-weights diagnostic (ignored): the same final LCM latent through the full SD 1.5 VAE and through TAESD (the tiny decoder of
/// the SDXS folder, same SD 1.x latent space; it takes the latent as the sampler holds it, no division by 0.18215). Different networks:
/// the pictures must look alike; the PSNR is a rough number. `BURITI_TEST_LATENT` (a `latent_final.f32` dump, [1,4,s,s]),
/// `BURITI_TEST_VAE` (the LCM `vae.safetensors`), `BURITI_TEST_TAESD`, `BURITI_TEST_OUT` (folder). Take the model mutex first.
#[test]
#[ignore]
fn real_lcm_latent_taesd_vs_full_vae() {
    use crate::imagegen::taesd::{Taesd, TaesdConfig};
    use crate::imagegen::vae::Vae;
    use crate::imagegen::weights::Weights;
    use std::sync::atomic::AtomicBool;
    let (Ok(tp), Ok(vp), Ok(lp)) = (std::env::var("BURITI_TEST_TAESD"), std::env::var("BURITI_TEST_VAE"), std::env::var("BURITI_TEST_LATENT")) else {
        println!("BURITI_TEST_TAESD, BURITI_TEST_VAE and BURITI_TEST_LATENT not set; nothing to do");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("BURITI_TEST_OUT").unwrap_or_else(|_| ".".into()));
    let raw = std::fs::read(&lp).unwrap();
    let data: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let side = ((data.len() / 4) as f64).sqrt() as usize;
    assert_eq!(side * side * 4, data.len());
    let x = Tensor::new(vec![1, 4, side, side], data).unwrap();
    let no = AtomicBool::new(false);
    let t0 = std::time::Instant::now();
    let wt = Weights::open(std::path::Path::new(&tp)).unwrap();
    let a = Taesd::load(&wt, TaesdConfig::sdxs()).unwrap().decode(&x, &|_| {}, &no).unwrap();
    let ta = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let wv = Weights::open(std::path::Path::new(&vp)).unwrap();
    let b = Vae::load(&wv).unwrap().decode(&x, &|_| {}, &no).unwrap();
    let tb = t1.elapsed().as_secs_f64();
    let mse = a.rgb.iter().zip(&b.rgb).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum::<f64>() / a.rgb.len() as f64;
    println!("LCM latent {side}x{side}: TAESD {ta:.1}s, full VAE {tb:.1}s, PSNR {:.2} dB", 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10());
    a.write_png(&out.join("lcm_taesd.png")).unwrap();
    b.write_png(&out.join("lcm_fullvae.png")).unwrap();
}

#[test]
fn the_lcm_catalog_entry_matches_what_the_pipeline_reads() {
    let e = crate::imagegen::catalog::find("lcm-dreamshaper-v7").expect("catalog entry");
    for n in ["unet.safetensors", "text_encoder.safetensors", "vae.safetensors", "vocab.json", "merges.txt", "unet_config.json", "vae_config.json", "scheduler_config.json", "LICENSE.md"] {
        assert!(e.files.iter().any(|f| f.name == n), "missing {n}");
    }
    assert_eq!((e.default_steps, e.max_steps, e.default_size), (4, 8, 512));
    assert_eq!(e.guidance, 8.0);
    assert!(e.max_steps as usize <= LcmConfig::dreamshaper_v7().original_steps);
    let f = |n: &str| e.files.iter().find(|f| f.name == n).unwrap();
    assert_eq!((f("unet.safetensors").size, f("unet.safetensors").sha256), (3_438_495_328, "7be468469c513f8614a73423aa009581295fbd8c903703450632b2275c0145a9"));
    assert_eq!(f("vae.safetensors").size, 334_643_268);
    // the tokenizer files are the SD-Turbo ones (same BPE)
    let sd = crate::imagegen::catalog::find("sd-turbo").unwrap();
    for n in ["vocab.json", "merges.txt"] {
        assert_eq!(f(n).sha256, sd.files.iter().find(|x| x.name == n).unwrap().sha256);
    }
    assert!(e.license.contains("MIT") && e.license.contains("OpenRAIL-M") && e.license_note.contains("OpenRAIL-M"));
}
