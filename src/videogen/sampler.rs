//! The sampler of the video engine: the flow-matching timestep schedule with the Wan "shift", an EULER step, classifier-free guidance,
//! the TI2V first-frame conditioning (mask blend re-applied after every step) and the deterministic starting noise.
//!
//! WHICH SOLVER AND WHY. The reference (Wan 2.2) uses `FlowUniPCMultistepScheduler`: UniPC order 2, `predict_x0`, `bh2`, with a
//! corrector and `lower_order_final`. Its predictor/corrector formulas have to be copied exactly from the reference file
//! (`fm_solvers_unipc.py`) to match it; they were NOT available in the study text and cannot be tested here without a reference run.
//! This module therefore ships the plain flow EULER step, which is exact for the straight paths of rectified flow in the limit and is
//! what the study names as the first stepping stone. It is NOT what the reference does and will not match it numerically; the
//! schedule (sigmas, shift, timesteps) IS the reference one, so a UniPC step can replace `euler_step` later without touching the rest.
//!
//! Conventions. The model predicts the velocity `v = noise - x0` of the path `x = (1 - sigma) * x0 + sigma * noise`. Sigma runs from 1
//! (pure noise) down to 0. A latent is laid out `[C][F][H][W]`, width fastest.

use crate::imagegen::noise::Philox;

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_VIDSAMPLER").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// Shape of a latent video.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentDims {
    pub c: usize,
    pub f: usize,
    pub h: usize,
    pub w: usize,
}

impl LatentDims {
    pub fn len(&self) -> usize {
        self.c * self.f * self.h * self.w
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn frame_len(&self) -> usize {
        self.h * self.w
    }
    /// Flat index of channel `c`, latent frame `f`, row `y`, column `x`.
    pub fn index(&self, c: usize, f: usize, y: usize, x: usize) -> usize {
        ((c * self.f + f) * self.h + y) * self.w + x
    }
}

/// Latent frames of a clip of `frames` pixel frames: `(frames - 1) / per_latent + 1` (4 for Wan: 9 frames are 3 latent frames).
pub fn latent_frames(frames: u32, per_latent: u32) -> usize {
    ((frames.saturating_sub(1)) / per_latent.max(1) + 1) as usize
}

/// The shifted sigma: `shift * s / (1 + (shift - 1) * s)`.
pub fn shift_sigma(s: f64, shift: f64) -> f64 {
    shift * s / (1.0 + (shift - 1.0) * s)
}

/// The sigmas of a run of `steps` steps: `steps + 1` values, from 1 down to the final 0. They are `linspace(1, 0, steps + 1)` with the
/// last point dropped (it is the 0 appended at the end), each one passed through the shift (study section 3.5). `shift` 1 = no shift.
pub fn sigmas(steps: u32, shift: f32) -> Vec<f32> {
    let n = steps.max(1) as usize;
    let shift = if plant(20) { 1.0 } else { shift as f64 };
    let mut v: Vec<f32> = (0..n).map(|i| shift_sigma(1.0 - i as f64 / n as f64, shift) as f32).collect();
    v.push(0.0);
    v
}

/// The timestep the model sees for a sigma: `sigma * 1000` cut to a whole number (the reference stores them as int64).
pub fn timestep_of(sigma: f32) -> f32 {
    let t = sigma as f64 * 1000.0;
    if plant(24) {
        t as f32
    } else {
        t.trunc() as f32
    }
}

/// One Euler step from `sigma` to `sigma_next` with the velocity `v`: `x + (sigma_next - sigma) * v` (in place).
pub fn euler_step(x: &mut [f32], v: &[f32], sigma: f32, sigma_next: f32) {
    let dt = if plant(21) { sigma - sigma_next } else { sigma_next - sigma };
    for (xi, vi) in x.iter_mut().zip(v) {
        *xi += dt * *vi;
    }
}

/// Classifier-free guidance: `uncond + g * (cond - uncond)`. Returns the guided velocity.
pub fn cfg_combine(cond: &[f32], uncond: &[f32], g: f32) -> Vec<f32> {
    if plant(23) {
        return cond.to_vec();
    }
    cond.iter().zip(uncond).map(|(c, u)| u + g * (c - u)).collect()
}

/// The first-frame conditioning of TI2V. `z0` is the encoded picture (a latent with at least one frame; only its frame 0 is used).
/// The mask is 0 on latent frame 0 and 1 elsewhere; the latent becomes `(1 - mask) * z + mask * x`, which puts the picture back on
/// frame 0 and leaves the rest alone. Call it on the starting noise and again after every step.
pub fn blend_first_frame(x: &mut [f32], z0: &[f32], d: LatentDims) {
    let n = d.frame_len();
    for c in 0..d.c {
        let at = d.index(c, 0, 0, 0);
        x[at..at + n].copy_from_slice(&z0[at..at + n]);
    }
}

/// The timestep of every latent frame the DiT sees: `t` everywhere, but 0 on the conditioned first frame (the per-token timestep of the
/// TI2V model; the mask is frame-wise, so one value per latent frame says the same).
pub fn frame_timesteps(frames: usize, t: f32, first_frame_conditioned: bool) -> Vec<f32> {
    let mut v = vec![t; frames];
    if first_frame_conditioned && !v.is_empty() {
        v[0] = 0.0;
    }
    v
}

/// The starting noise: standard normal values from the seed (Philox 4x32-10 of the image engine, so the same seed always gives the same
/// video; it does not equal PyTorch's `randn`, so a comparison with the reference must inject the noise tensor from a file).
pub fn initial_noise(seed: u64, d: LatentDims) -> Vec<f32> {
    Philox::new(seed).randn(d.len())
}

/// One whole sampling step: guided velocity, Euler update and (when `z0` is given) the first-frame blend. `cond` and `uncond` are the two
/// predictions of the model at `sigma`; `uncond` is `None` when guidance is off (a single forward).
pub fn step(x: &mut [f32], cond: &[f32], uncond: Option<&[f32]>, g: f32, sigma: f32, sigma_next: f32, z0: Option<&[f32]>, d: LatentDims) {
    match uncond {
        Some(u) => {
            let v = cfg_combine(cond, u, g);
            euler_step(x, &v, sigma, sigma_next);
        }
        None => euler_step(x, cond, sigma, sigma_next),
    }
    if let Some(z) = z0 {
        if !plant(22) {
            blend_first_frame(x, z, d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shift_table_of_four_steps_at_shift_five() {
        // linspace(1,0,5)[..4] = 1, .75, .5, .25 -> 5s/(1+4s) = 1, .9375, .8333.., .625, then the final 0
        let s = sigmas(4, 5.0);
        let want = [1.0f64, 0.9375, 5.0 * 0.5 / 3.0, 0.625, 0.0];
        assert_eq!(s.len(), 5);
        for (a, b) in s.iter().zip(want) {
            assert!((*a as f64 - b).abs() < 1e-6, "{s:?}");
        }
        let t: Vec<f32> = s.iter().map(|&x| timestep_of(x)).collect();
        assert_eq!(t, vec![1000.0, 937.0, 833.0, 625.0, 0.0], "the timesteps are cut to whole numbers");
    }

    #[test]
    fn shift_one_is_the_plain_linear_schedule() {
        let s = sigmas(2, 1.0);
        assert_eq!(s, vec![1.0, 0.5, 0.0]);
    }

    #[test]
    fn the_sigmas_fall_and_end_at_zero_for_the_real_step_counts() {
        for steps in [1u32, 2, 9, 30, 50] {
            let s = sigmas(steps, 5.0);
            assert_eq!(s.len(), steps as usize + 1);
            assert_eq!(s[0], 1.0);
            assert_eq!(*s.last().unwrap(), 0.0);
            assert!(s.windows(2).all(|w| w[0] > w[1]), "strictly falling: {s:?}");
        }
    }

    /// A scalar problem with a known answer: the data is `a`, so the velocity of the straight path at `x`, `sigma` is `(x - a) / sigma`.
    /// Euler is exact on it; the f64 reference is written here independently (the closed form of one step).
    #[test]
    fn euler_on_a_scalar_straight_path_matches_the_f64_closed_form_and_lands_on_the_data() {
        let a = 0.7f64;
        let eps = -1.3f64;
        for steps in [1u32, 2, 7, 30] {
            let s = sigmas(steps, 5.0);
            let mut x = [(1.0 * eps + 0.0 * a) as f32]; // sigma 1: pure noise
            let mut xr = eps;
            for i in 0..steps as usize {
                let v = [((x[0] as f64 - a) / s[i] as f64) as f32];
                euler_step(&mut x, &v, s[i], s[i + 1]);
                // closed form of the same step in f64
                let (s0, s1) = (s[i] as f64, s[i + 1] as f64);
                xr = xr * s1 / s0 + a * (1.0 - s1 / s0);
            }
            assert!((x[0] as f64 - xr).abs() < 2e-4 * (1.0 + xr.abs()), "steps {steps}: {} vs {xr}", x[0]);
            assert!((x[0] as f64 - a).abs() < 2e-4, "steps {steps}: ended at {} instead of {a}", x[0]);
        }
    }

    #[test]
    fn one_euler_step_by_hand() {
        let mut x = [2.0f32, -1.0];
        euler_step(&mut x, &[1.0, 4.0], 1.0, 0.5);
        assert_eq!(x, [1.5, -3.0]);
    }

    #[test]
    fn guidance_is_uncond_plus_g_times_the_difference() {
        let g = cfg_combine(&[3.0, 1.0], &[1.0, 1.0], 5.0);
        assert_eq!(g, vec![11.0, 1.0]);
        assert_eq!(cfg_combine(&[3.0], &[1.0], 1.0), vec![3.0], "guidance 1 is the conditional prediction");
        assert_eq!(cfg_combine(&[3.0], &[1.0], 0.0), vec![1.0]);
    }

    #[test]
    fn the_first_frame_blend_restores_frame_zero_only() {
        let d = LatentDims { c: 2, f: 3, h: 1, w: 2 };
        let z0: Vec<f32> = (0..d.len()).map(|i| 100.0 + i as f32).collect();
        let mut x = vec![0.5f32; d.len()];
        blend_first_frame(&mut x, &z0, d);
        for c in 0..2 {
            for f in 0..3 {
                for xx in 0..2 {
                    let i = d.index(c, f, 0, xx);
                    if f == 0 {
                        assert_eq!(x[i], z0[i]);
                    } else {
                        assert_eq!(x[i], 0.5);
                    }
                }
            }
        }
    }

    #[test]
    fn a_step_with_a_picture_keeps_the_first_frame_fixed_after_the_update() {
        let d = LatentDims { c: 1, f: 2, h: 1, w: 2 };
        let z0 = vec![9.0f32, 9.0, 0.0, 0.0];
        let mut x = vec![9.0f32, 9.0, 1.0, 1.0];
        let v = vec![1.0f32; 4];
        step(&mut x, &v, None, 0.0, 1.0, 0.5, Some(&z0), d);
        assert_eq!(x, vec![9.0, 9.0, 0.5, 0.5], "frame 0 is the picture again, frame 1 moved by dt * v = -0.5");
    }

    #[test]
    fn a_step_without_a_picture_moves_every_frame_and_guidance_is_used() {
        let d = LatentDims { c: 1, f: 2, h: 1, w: 1 };
        let mut x = vec![1.0f32, 1.0];
        step(&mut x, &[2.0, 2.0], Some(&[1.0, 1.0]), 3.0, 1.0, 0.5, None, d); // v = 1 + 3 * 1 = 4, dt = -0.5
        assert_eq!(x, vec![-1.0, -1.0]);
    }

    #[test]
    fn frame_timesteps_zero_the_conditioned_frame() {
        assert_eq!(frame_timesteps(3, 800.0, true), vec![0.0, 800.0, 800.0]);
        assert_eq!(frame_timesteps(3, 800.0, false), vec![800.0; 3]);
    }

    #[test]
    fn the_frame_rule_and_latent_counts() {
        assert_eq!(latent_frames(1, 4), 1);
        assert_eq!(latent_frames(9, 4), 3);
        assert_eq!(latent_frames(81, 4), 21);
        assert_eq!(latent_frames(121, 4), 31);
    }

    #[test]
    fn the_noise_is_deterministic_for_a_seed_and_differs_between_seeds() {
        let d = LatentDims { c: 4, f: 2, h: 3, w: 3 };
        let a = initial_noise(7, d);
        assert_eq!(a.len(), d.len());
        assert_eq!(a, initial_noise(7, d));
        assert_ne!(a, initial_noise(8, d));
        assert!(a.iter().all(|v| v.is_finite()));
    }
}
