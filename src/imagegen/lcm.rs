//! The Latent Consistency Model path (LCM-Dreamshaper-v7): the `LCMScheduler` of diffusers and the guidance-scale embedding that the
//! LCM UNet takes as an extra input. One UNet pass per step (no classifier-free double pass: the guidance was distilled into the
//! network and enters through `time_cond_proj`), a fresh Gaussian noise between steps.
//!
//! Written from diffusers v0.31.0 `schedulers/scheduling_lcm.py` (`set_timesteps`, `get_scalings_for_boundary_condition_discrete`,
//! `step`) and `pipelines/latent_consistency_models/pipeline_latent_consistency_text2img.py` (`get_guidance_scale_embedding`, the
//! `w = guidance_scale - 1` line); the exact lines are quoted in the decision draft. The tables are f64, the latent arithmetic is f32
//! (diffusers keeps the tables in f32 torch tensors: the difference is below 1e-6 relative and is not a defect).
//!
//! The noise: the initial latent uses the Philox offset 0 (`noise.rs`, the same numbers as stable-diffusion.cpp's `--rng cuda`), and
//! the fresh noise of step `k` (for every step but the last) is the next `randn` call of the SAME generator, that is the offset
//! `k + 1`, which is also what stable-diffusion.cpp's `IIDGaussianNoiseSampler` draws. diffusers draws it from `torch.randn`, so a
//! picture of this engine is NOT the same as a diffusers picture for the same seed; only the algorithm is the same.

use super::ops::Tensor;
use super::sched::{SchedConfig, Spacing};

/// Test-only planted defects (`BURITI_PLANT_LCM1=<n>`): 1 a wrong `c_skip`, 2 noise also added after the last step, 3 a wrong timestep
/// list, 4 the guidance embedding with the wrong frequencies, 5 the guidance condition added at the wrong place of the UNet (`unet.rs`),
/// 6 `w = guidance` instead of `guidance - 1`, 7 cos and sin swapped in the guidance embedding, 8 the previous alpha is not square-rooted.
/// Never true outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_LCM1").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone, Debug, PartialEq)]
pub struct LcmConfig {
    /// the training schedule (betas)
    pub base: SchedConfig,
    /// `original_inference_steps`: the length of the distillation schedule the inference steps are taken from (50)
    pub original_steps: usize,
    /// `timestep_scaling` of the boundary conditions (10)
    pub timestep_scaling: f64,
}

impl LcmConfig {
    /// `scheduler/scheduler_config.json` of LCM-Dreamshaper-v7.
    pub fn dreamshaper_v7() -> LcmConfig {
        LcmConfig { base: SchedConfig { spacing: Spacing::Leading, ..SchedConfig::sd_turbo() }, original_steps: 50, timestep_scaling: 10.0 }
    }

    /// Reads a diffusers `LCMScheduler` config. Options this engine does not have (thresholding, sample clipping, trained betas,
    /// zero-SNR rescaling, a prediction type other than epsilon) are an error, never ignored.
    pub fn from_json(text: &str) -> Result<LcmConfig, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("scheduler_config.json is not valid JSON: {e}"))?;
        match v.get("_class_name").and_then(|x| x.as_str()) {
            Some("LCMScheduler") => {}
            Some(o) => return Err(format!("the scheduler {o} does not fit a model with a guidance input (LCMScheduler expected)")),
            None => return Err("scheduler_config.json: no _class_name".into()),
        }
        let flag = |k: &str| v.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
        for k in ["thresholding", "clip_sample", "rescale_betas_zero_snr"] {
            if flag(k) {
                return Err(format!("scheduler_config.json: {k} is not supported by this engine"));
            }
        }
        if v.get("trained_betas").is_some_and(|x| !x.is_null()) {
            return Err("scheduler_config.json: trained_betas is not supported by this engine".into());
        }
        let base = SchedConfig::from_json(text)?;
        if base.prediction != super::sched::Prediction::Epsilon {
            return Err("scheduler_config.json: a prediction type other than epsilon is not supported by this engine".into());
        }
        let original_steps = v.get("original_inference_steps").and_then(|x| x.as_u64()).unwrap_or(50) as usize;
        let timestep_scaling = v.get("timestep_scaling").and_then(|x| x.as_f64()).unwrap_or(10.0);
        if original_steps == 0 || original_steps > base.train_steps {
            return Err("scheduler_config.json: original_inference_steps must be 1 to num_train_timesteps".into());
        }
        if !(timestep_scaling.is_finite() && timestep_scaling > 0.0) {
            return Err("scheduler_config.json: timestep_scaling must be positive".into());
        }
        Ok(LcmConfig { base, original_steps, timestep_scaling })
    }

    /// `alphas_cumprod` of the training schedule (diffusers: `cumprod(1 - betas)`), f64.
    pub fn alphas_cumprod(&self) -> Vec<f64> {
        let c = &self.base;
        let n = c.train_steps;
        let mut ac = 1.0f64;
        (0..n)
            .map(|i| {
                let f = i as f64 / (n - 1) as f64;
                let beta = match c.beta_schedule {
                    super::sched::BetaSchedule::ScaledLinear => {
                        let (a, b) = (c.beta_start.sqrt(), c.beta_end.sqrt());
                        let s = a + (b - a) * f;
                        s * s
                    }
                    super::sched::BetaSchedule::Linear => c.beta_start + (c.beta_end - c.beta_start) * f,
                };
                ac *= 1.0 - beta;
                ac
            })
            .collect()
    }
}

/// The plan for one image: `timesteps[k]` is what the UNet gets at step `k`; the per-step scalars are tabulated once.
#[derive(Clone, Debug)]
pub struct LcmSchedule {
    pub timesteps: Vec<usize>,
    /// `alphas_cumprod[t_k]`
    ac: Vec<f64>,
    /// `alphas_cumprod[t_{k+1}]` (the last entry is unused: the last step adds no noise)
    ac_prev: Vec<f64>,
    c_skip: Vec<f64>,
    c_out: Vec<f64>,
}

impl LcmSchedule {
    /// `set_timesteps(steps, original_inference_steps)` of diffusers: the distillation schedule is `(1..=original) * k - 1`
    /// (`k = train / original`), reversed, and `steps` entries are taken at the indices `floor(linspace(0, original, steps, endpoint=False))`
    /// (numpy arithmetic: `i * (original / steps)`).
    pub fn new(cfg: &LcmConfig, steps: usize) -> Result<LcmSchedule, String> {
        let orig = cfg.original_steps;
        if steps == 0 || steps > orig {
            return Err(format!("the number of steps must be 1 to {orig}"));
        }
        let k = cfg.base.train_steps / orig;
        let origin: Vec<usize> = (1..=orig).rev().map(|i| i * k - 1).collect();
        let step = orig as f64 / steps as f64;
        let timesteps: Vec<usize> = (0..steps)
            .map(|i| {
                let idx = (i as f64 * step).floor() as usize + usize::from(super::lcm::plant(3));
                origin[idx.min(orig - 1)]
            })
            .collect();
        let table = cfg.alphas_cumprod();
        let mut ac = Vec::with_capacity(steps);
        let mut ac_prev = Vec::with_capacity(steps);
        let mut c_skip = Vec::with_capacity(steps);
        let mut c_out = Vec::with_capacity(steps);
        for (i, &t) in timesteps.iter().enumerate() {
            ac.push(table[t]);
            // the last step has no previous timestep: diffusers uses `timestep` itself there, and then adds no noise
            ac_prev.push(table[timesteps.get(i + 1).copied().unwrap_or(t)]);
            // get_scalings_for_boundary_condition_discrete: sigma_data 0.5
            let sd = 0.5f64;
            let st = t as f64 * cfg.timestep_scaling;
            let cs = if super::lcm::plant(1) { st / (st * st + sd * sd).sqrt() } else { sd * sd / (st * st + sd * sd) };
            c_skip.push(cs);
            c_out.push(st / (st * st + sd * sd).sqrt());
        }
        Ok(LcmSchedule { timesteps, ac, ac_prev, c_skip, c_out })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    /// The scheduler `step` for epsilon prediction: `x` (the sample at step `k`) becomes the sample of the next step. `noise` is the
    /// fresh standard normal noise for this step; it is used for every step but the last (a last step returns `denoised`, so after
    /// the last call `x` is the finished latent).
    pub fn step(&self, x: &mut Tensor, eps: &Tensor, k: usize, noise: Option<&[f32]>) -> Result<(), String> {
        if k >= self.steps() {
            return Err("the step index is past the last step".into());
        }
        if x.shape != eps.shape {
            return Err("the UNet output and the latent have different shapes".into());
        }
        let last = k + 1 == self.steps();
        let add_noise = !last || super::lcm::plant(2);
        let noise = match (add_noise, noise) {
            (true, Some(n)) if n.len() == x.data.len() => Some(n),
            (true, _) => return Err("a step before the last needs a fresh noise of the size of the latent".into()),
            (false, _) => None,
        };
        let (ac, cs, co) = (self.ac[k], self.c_skip[k], self.c_out[k]);
        // predicted x0 = (x - sqrt(1-ac) eps) / sqrt(ac); denoised = c_out x0 + c_skip x
        let (sa, sb) = (ac.sqrt(), (1.0 - ac).sqrt());
        let a = (cs + co / sa) as f32;
        let b = (co * sb / sa) as f32;
        let (pa, pb) = if super::lcm::plant(8) { (self.ac_prev[k] as f32, (1.0 - self.ac_prev[k]).sqrt() as f32) } else { (self.ac_prev[k].sqrt() as f32, (1.0 - self.ac_prev[k]).sqrt() as f32) };
        match noise {
            Some(n) => {
                for ((v, e), z) in x.data.iter_mut().zip(&eps.data).zip(n) {
                    let den = a * *v - b * *e;
                    *v = pa * den + pb * *z;
                }
            }
            None => {
                for (v, e) in x.data.iter_mut().zip(&eps.data) {
                    *v = a * *v - b * *e;
                }
            }
        }
        Ok(())
    }
}

/// `get_guidance_scale_embedding(w = guidance - 1, embedding_dim)` of diffusers: `w` is scaled by 1000, the frequencies are
/// `exp(-ln(10000) i / (half - 1))` for `i < half` (note `half - 1`, unlike the timestep embedding), the layout is `[sin | cos]`
/// (sin first, unlike the timestep embedding of these UNets), zero padded when `dim` is odd.
pub fn guidance_embedding(guidance: f64, dim: usize) -> Vec<f32> {
    let w = (if super::lcm::plant(6) { guidance } else { guidance - 1.0 }) * 1000.0;
    let half = dim / 2;
    let mut e = vec![0f32; dim];
    // diffusers divides by half - 1 (a dimension below 4 has no meaning for it; 1 keeps this function total)
    let denom = if super::lcm::plant(4) { half as f64 } else { (half as f64 - 1.0).max(1.0) };
    for i in 0..half {
        let f = (-(10000f64.ln()) * i as f64 / denom).exp();
        let a = w * f;
        let (s, c) = (a.sin() as f32, a.cos() as f32);
        if super::lcm::plant(7) {
            e[i] = c;
            e[half + i] = s;
        } else {
            e[i] = s;
            e[half + i] = c;
        }
    }
    e
}

#[cfg(test)]
#[path = "lcm_tests.rs"]
mod tests;
