//! The Euler discrete scheduler of the distilled SD models (SD-Turbo, SDXS): sigma table from the beta schedule, the timesteps
//! for 1 to N steps (`trailing`, `leading` or `linspace` spacing), the input scaling and the Euler update (SPEC C.3).
//! The tables are computed in f64; the latent arithmetic is f32.

use super::ops::Tensor;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spacing {
    Trailing,
    Leading,
    Linspace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BetaSchedule {
    ScaledLinear,
    Linear,
}

/// What the UNet predicts: the noise (every model so far) or the clean latent (the 1-step SDXL-Lightning checkpoint, `prediction_type` "sample").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prediction {
    Epsilon,
    Sample,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchedConfig {
    pub train_steps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
    pub beta_schedule: BetaSchedule,
    pub spacing: Spacing,
    pub steps_offset: usize,
    pub prediction: Prediction,
}

impl SchedConfig {
    /// `scheduler/scheduler_config.json` of SD-Turbo.
    pub fn sd_turbo() -> SchedConfig {
        SchedConfig {
            train_steps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
            beta_schedule: BetaSchedule::ScaledLinear,
            spacing: Spacing::Trailing,
            steps_offset: 1,
            prediction: Prediction::Epsilon,
        }
    }

    /// Reads the fields of a diffusers `scheduler_config.json` (missing fields keep the SD-Turbo values; an unknown `beta_schedule`,
    /// `timestep_spacing` or `prediction_type` other than epsilon is an error, never a silent guess).
    pub fn from_json(text: &str) -> Result<SchedConfig, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("scheduler_config.json is not valid JSON: {e}"))?;
        let mut c = SchedConfig::sd_turbo();
        if let Some(n) = v.get("num_train_timesteps").and_then(|x| x.as_u64()) {
            c.train_steps = n as usize;
        }
        if let Some(x) = v.get("beta_start").and_then(|x| x.as_f64()) {
            c.beta_start = x;
        }
        if let Some(x) = v.get("beta_end").and_then(|x| x.as_f64()) {
            c.beta_end = x;
        }
        if let Some(n) = v.get("steps_offset").and_then(|x| x.as_u64()) {
            c.steps_offset = n as usize;
        }
        if let Some(s) = v.get("beta_schedule").and_then(|x| x.as_str()) {
            c.beta_schedule = match s {
                "scaled_linear" => BetaSchedule::ScaledLinear,
                "linear" => BetaSchedule::Linear,
                o => return Err(format!("unsupported beta_schedule {o:?}")),
            };
        }
        if let Some(s) = v.get("timestep_spacing").and_then(|x| x.as_str()) {
            c.spacing = match s {
                "trailing" => Spacing::Trailing,
                "leading" => Spacing::Leading,
                "linspace" => Spacing::Linspace,
                o => return Err(format!("unsupported timestep_spacing {o:?}")),
            };
        }
        if let Some(s) = v.get("prediction_type").and_then(|x| x.as_str()) {
            c.prediction = match s {
                "epsilon" => Prediction::Epsilon,
                "sample" => Prediction::Sample,
                o => return Err(format!("unsupported prediction_type {o:?} (only epsilon and sample)")),
            };
        }
        if c.train_steps < 2 {
            return Err("num_train_timesteps must be at least 2".into());
        }
        Ok(c)
    }

    /// `sigma_i = sqrt((1 - ac_i) / ac_i)` for every training step, in f64.
    pub fn sigma_table(&self) -> Vec<f64> {
        let n = self.train_steps;
        let mut ac = 1.0f64;
        (0..n)
            .map(|i| {
                let f = i as f64 / (n - 1) as f64;
                let beta = match self.beta_schedule {
                    BetaSchedule::ScaledLinear => {
                        let (a, b) = (self.beta_start.sqrt(), self.beta_end.sqrt());
                        let s = a + (b - a) * f;
                        s * s
                    }
                    BetaSchedule::Linear => self.beta_start + (self.beta_end - self.beta_start) * f,
                };
                ac *= 1.0 - beta;
                ((1.0 - ac) / ac).sqrt()
            })
            .collect()
    }
}

/// numpy `round`: half to even.
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// The plan for one image: `timesteps[k]` is the integer timestep given to the UNet at step k, `sigmas` has `n + 1` entries
/// (`sigma_0 .. sigma_{n-1}`, then 0).
#[derive(Clone, Debug)]
pub struct Schedule {
    pub timesteps: Vec<usize>,
    pub sigmas: Vec<f64>,
    /// the standard deviation of the initial noise
    pub init_sigma: f64,
    pub prediction: Prediction,
}

impl Schedule {
    pub fn new(cfg: &SchedConfig, steps: usize) -> Result<Schedule, String> {
        let t = cfg.train_steps;
        if steps == 0 || steps > t {
            return Err(format!("the number of steps must be 1 to {t}"));
        }
        let table = cfg.sigma_table();
        let n = steps as f64;
        let ts: Vec<f64> = match cfg.spacing {
            Spacing::Trailing => (0..steps).map(|k| round_even(t as f64 - k as f64 * (t as f64 / n)) - 1.0).collect(),
            Spacing::Leading => {
                let ratio = (t / steps) as f64;
                (0..steps).rev().map(|k| round_even(k as f64 * ratio) + cfg.steps_offset as f64).collect()
            }
            Spacing::Linspace => (0..steps)
                .rev()
                .map(|k| {
                    let step = if steps == 1 { 0.0 } else { (t - 1) as f64 * k as f64 / (steps - 1) as f64 };
                    round_even(step)
                })
                .collect(),
        };
        let mut timesteps = Vec::with_capacity(steps);
        let mut sigmas = Vec::with_capacity(steps + 1);
        for v in ts {
            if v < 0.0 || v as usize >= t {
                return Err(format!("timestep {v} is outside 0..{t}"));
            }
            timesteps.push(v as usize);
            sigmas.push(table[v as usize]);
        }
        sigmas.push(0.0);
        let smax = sigmas.iter().cloned().fold(0.0, f64::max);
        let init_sigma = if cfg.spacing == Spacing::Leading { (smax * smax + 1.0).sqrt() } else { smax };
        Ok(Schedule { timesteps, sigmas, init_sigma, prediction: cfg.prediction })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    /// `x / sqrt(sigma_k^2 + 1)`: the input of the UNet at step `k`.
    pub fn scale_input(&self, x: &Tensor, k: usize) -> Tensor {
        let s = self.sigmas[k];
        let f = if super::unet::plant(40) { 1.0 } else { (1.0 / (s * s + 1.0).sqrt()) as f32 };
        Tensor { shape: x.shape.clone(), data: x.data.iter().map(|v| v * f).collect() }
    }

    /// The initial latent: standard normal noise times `init_sigma`.
    pub fn initial_latent(&self, noise: &[f32], shape: &[usize]) -> Result<Tensor, String> {
        let f = self.init_sigma as f32;
        Tensor::new(shape.to_vec(), noise.iter().map(|v| v * f).collect())
    }

    /// `(sigma_up, sigma_down)` of step `k` of diffusers `EulerAncestralDiscreteScheduler.step`: the step goes down to `sigma_down` and
    /// `sigma_up` of fresh noise brings the level back to `sigma_{k+1}`. Both are 0 on the last step (`sigma_{k+1}` = 0).
    pub fn ancestral_sigmas(&self, k: usize) -> (f64, f64) {
        let (from, to) = (self.sigmas[k], self.sigmas[k + 1]);
        let up2 = to * to * (from * from - to * to) / (from * from);
        let up = if super::sdxl::plant_turbo(2) { to } else { up2.max(0.0).sqrt() };
        (up, (to * to - up * up).max(0.0).sqrt())
    }

    /// The Euler ancestral step for epsilon prediction (SDXL-Turbo): `x += eps * (sigma_down - sigma_k) + noise * sigma_up`. `noise` is
    /// standard normal, fresh for every step; it is needed only when `sigma_up` is above 0 (never on the last step).
    pub fn step_ancestral(&self, x: &mut Tensor, eps: &Tensor, k: usize, noise: Option<&[f32]>) -> Result<(), String> {
        if x.shape != eps.shape {
            return Err("the UNet output and the latent have different shapes".into());
        }
        if self.prediction != Prediction::Epsilon {
            return Err("the ancestral sampler takes a model that predicts the noise".into());
        }
        let (up, down) = self.ancestral_sigmas(k);
        let to = self.sigmas[k + 1];
        let d = (if super::sdxl::plant_turbo(3) { to } else { down } - self.sigmas[k]) as f32;
        for (a, b) in x.data.iter_mut().zip(&eps.data) {
            *a += *b * d;
        }
        if up > 0.0 {
            let z = noise.filter(|z| z.len() == x.data.len()).ok_or("the ancestral sampler needs fresh noise of the size of the latent")?;
            let s = if super::sdxl::plant_turbo(6) { to } else { up } as f32;
            if !super::sdxl::plant_turbo(4) {
                for (a, n) in x.data.iter_mut().zip(z) {
                    *a += *n * s;
                }
            }
        }
        Ok(())
    }

    /// The Euler step for epsilon prediction without churn: `x += eps * (sigma_{k+1} - sigma_k)`.
    pub fn step(&self, x: &mut Tensor, eps: &Tensor, k: usize) -> Result<(), String> {
        if x.shape != eps.shape {
            return Err("the UNet output and the latent have different shapes".into());
        }
        let d = (self.sigmas[k + 1] - self.sigmas[k]) as f32;
        // x0 prediction (diffusers `prediction_type="sample"`): the output IS the clean latent; the derivative is (x - x0) / sigma
        if self.prediction == Prediction::Sample && !super::sdxl::plant(11) {
            let sig = self.sigmas[k] as f32;
            for (a, b) in x.data.iter_mut().zip(&eps.data) {
                let deriv = (*a - *b) / sig;
                *a += deriv * d;
            }
            return Ok(());
        }
        for (a, b) in x.data.iter_mut().zip(&eps.data) {
            *a += *b * d;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An independent, deliberately naive version of the table: the product written as a running multiplication of the
    /// complement of a beta computed from the formula with explicit powers.
    fn naive_sigma(i: usize) -> f64 {
        let mut ac = 1.0f64;
        for j in 0..=i {
            let a = 0.00085f64.powf(0.5);
            let b = 0.012f64.powf(0.5);
            let beta = (a + (b - a) * (j as f64) / 999.0).powi(2);
            ac *= 1.0 - beta;
        }
        ((1.0 - ac) / ac).powf(0.5)
    }

    #[test]
    fn sigma_table_matches_the_spec_values_and_the_naive_version() {
        let t = SchedConfig::sd_turbo().sigma_table();
        assert_eq!(t.len(), 1000);
        assert!((t[0] - 0.029167158151720367).abs() < 1e-12, "{}", t[0]);
        assert!((t[999] - 14.614641229333646).abs() < 1e-9, "{}", t[999]);
        for i in [0, 1, 100, 249, 332, 499, 666, 749, 998, 999] {
            assert!((t[i] - naive_sigma(i)).abs() < 1e-12 * t[i].max(1.0), "i={i}");
        }
        assert!(t.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn trailing_schedules_match_the_spec_table() {
        let cfg = SchedConfig::sd_turbo();
        let want: [(usize, &[usize], &[f64]); 4] = [
            (1, &[999], &[14.61464, 0.0]),
            (2, &[999, 499], &[14.61464, 1.61289, 0.0]),
            (3, &[999, 666, 332], &[14.61464, 2.91831, 0.92921, 0.0]),
            (4, &[999, 749, 499, 249], &[14.61464, 4.08173, 1.61289, 0.69320, 0.0]),
        ];
        for (n, ts, sg) in want {
            let s = Schedule::new(&cfg, n).unwrap();
            assert_eq!(s.timesteps, ts, "n={n}");
            assert_eq!(s.sigmas.len(), sg.len());
            for (a, b) in s.sigmas.iter().zip(sg) {
                assert!((a - b).abs() < 6e-6, "n={n}: {a} vs {b}");
            }
            // the naive recomputation: t_k = round(1000 - k*1000/n) - 1
            for k in 0..n {
                let t = (1000.0 - k as f64 * 1000.0 / n as f64 + 0.5).floor() as usize - 1;
                assert_eq!(t, s.timesteps[k], "n={n} k={k}");
                assert!((s.sigmas[k] - naive_sigma(s.timesteps[k])).abs() < 1e-9);
            }
            assert!((s.init_sigma - 14.614641229333646).abs() < 1e-9);
        }
    }

    #[test]
    fn leading_and_linspace_follow_diffusers() {
        let mut cfg = SchedConfig::sd_turbo();
        cfg.spacing = Spacing::Leading;
        let s = Schedule::new(&cfg, 4).unwrap();
        // arange(0, 4) * 250 = 0 250 500 750, reversed, + steps_offset 1
        assert_eq!(s.timesteps, vec![751, 501, 251, 1]);
        assert!(s.init_sigma > s.sigmas[0]); // sqrt(sigma_max^2 + 1)
        cfg.spacing = Spacing::Linspace;
        let s = Schedule::new(&cfg, 3).unwrap();
        assert_eq!(s.timesteps, vec![999, 500, 0]); // linspace(0, 999, 3) = 0, 499.5, 999: 499.5 rounds to even = 500
        let s1 = Schedule::new(&cfg, 1).unwrap();
        assert_eq!(s1.timesteps, vec![0]);
        assert!(Schedule::new(&cfg, 0).is_err());
        assert!(Schedule::new(&cfg, 1001).is_err());
    }

    #[test]
    fn one_step_gives_sigma_times_noise_minus_eps_and_the_input_scale() {
        let cfg = SchedConfig::sd_turbo();
        let s = Schedule::new(&cfg, 1).unwrap();
        let noise = [0.5f32, -1.0, 2.0, 0.25];
        let mut x = s.initial_latent(&noise, &[1, 4, 1, 1]).unwrap();
        let sig = s.sigmas[0];
        for (a, n) in x.data.iter().zip(&noise) {
            assert!((*a as f64 - sig * *n as f64).abs() < 1e-5);
        }
        let inp = s.scale_input(&x, 0);
        let f = 1.0 / (sig * sig + 1.0).sqrt();
        for (a, b) in inp.data.iter().zip(&x.data) {
            assert!((*a as f64 - *b as f64 * f).abs() < 1e-5);
        }
        let eps = Tensor::new(vec![1, 4, 1, 1], vec![0.1, 0.2, -0.3, 0.4]).unwrap();
        s.step(&mut x, &eps, 0).unwrap();
        for i in 0..4 {
            // x_1 = sigma_0 * (noise - eps)  (SPEC C.3)
            let want = sig * (noise[i] as f64 - eps.data[i] as f64);
            assert!((x.data[i] as f64 - want).abs() < 1e-4, "{} vs {want}", x.data[i]);
        }
        let bad = Tensor::zeros(&[1, 3, 1, 1]);
        assert!(s.step(&mut x, &bad, 0).is_err());
    }

    #[test]
    fn config_parsing() {
        let j = r#"{"num_train_timesteps":1000,"beta_start":0.00085,"beta_end":0.012,"beta_schedule":"scaled_linear",
                    "prediction_type":"epsilon","timestep_spacing":"trailing","steps_offset":1}"#;
        assert_eq!(SchedConfig::from_json(j).unwrap(), SchedConfig::sd_turbo());
        assert!(SchedConfig::from_json(r#"{"prediction_type":"v_prediction"}"#).is_err());
        assert!(SchedConfig::from_json(r#"{"beta_schedule":"cosine"}"#).is_err());
        assert!(SchedConfig::from_json("nope").is_err());
    }
}
