//! UniPC sampler for the Wan video engine (ROADMAP item 30). Selectable per request (`GenRequest::sampler`, JSON field `sampler`:
//! `"euler"` (default) or `"unipc"`); `sampler.rs` (Euler) is untouched.
//!
//! WHAT IS IMPLEMENTED. The multistep UniPC solver (Zhao et al. 2023) as the Wan 2.2 reference uses it (`FlowUniPCMultistepScheduler`,
//! `fm_solvers_unipc.py`): `prediction_type = flow_prediction`, `predict_x0 = true`, `solver_order = 2`, `solver_type = bh2`,
//! `lower_order_final = true`, `final_sigmas_type = zero`, a corrector (UniC) before every predictor (UniP) except on the first step.
//! The model output is a velocity `v`; the solver works on the data prediction `x0 = x - sigma * v` (flow: `alpha = 1 - sigma`,
//! `lambda = ln(alpha / sigma)`).
//!
//! The formulas were written FROM MEMORY of the paper and of the reference file; the reference could not be read or run here. See
//! `DECISION-DRAFT.md` of the round for the list of what was not certain. What the tests prove is: (1) the code equals an independent
//! scalar f64 re-implementation written in the tests, step by step; (2) on a toy flow ODE with a known exact solution the error falls
//! about 4x when the steps double (order 2) while Euler falls about 2x (order 1); (3) a constant data prediction is reproduced exactly.
//! They do NOT prove equality with the Python reference.
//!
//! The schedule is the one of `FlowUniPCMultistepScheduler.set_timesteps`: `sigmas = shift(linspace(sigma_max, 0, n + 1)[:-1])` and a final
//! 0, where `sigma_max = 1 - 1/1000 = 0.999` (the scheduler builds its training sigmas as `1 - linspace(1, 1/1000, 1000)[::-1]`, so the
//! largest is 0.999, NOT 1: at sigma 1 `lambda` would be -inf). With shift 5 the first sigma is 0.99980 and the first timestep 999. The
//! Euler path of `sampler.rs` starts from sigma 1.0 and timestep 1000; that difference is deliberate and kept (Euler is not changed).

use super::sampler::{blend_first_frame, cfg_combine, shift_sigma, LatentDims};

#[cfg(test)]
fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A55_UNIPC").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// Which solver the sampling loop uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SamplerKind {
    /// The plain flow Euler step (`sampler.rs`). The default until the owner decides otherwise.
    #[default]
    Euler,
    /// UniPC order 2, `bh2`, with corrector (this file).
    UniPc,
}

impl SamplerKind {
    /// `"euler"` or `"unipc"` (also `uni_pc`, `uni-pc`), any case. `None` for anything else.
    pub fn parse(s: &str) -> Option<SamplerKind> {
        match s.trim().to_ascii_lowercase().as_str() {
            "euler" => Some(SamplerKind::Euler),
            "unipc" | "uni_pc" | "uni-pc" => Some(SamplerKind::UniPc),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            SamplerKind::Euler => "euler",
            SamplerKind::UniPc => "unipc",
        }
    }
}

/// The largest training sigma of the reference scheduler (`1 - 1/num_train_timesteps`).
pub const SIGMA_MAX: f64 = 0.999;

/// The sigmas of a UniPC run of `steps` steps: `steps + 1` values (the last one is the final 0), `shift` applied once.
pub fn unipc_sigmas(steps: u32, shift: f32) -> Vec<f64> {
    let n = steps.max(1) as usize;
    let top = if plant(4) { 1.0 } else { SIGMA_MAX };
    let shift = shift as f64;
    let mut v: Vec<f64> = (0..n).map(|i| shift_sigma(top * (1.0 - i as f64 / n as f64), shift)).collect();
    v.push(0.0);
    v
}

/// The timestep the model sees for a sigma: `sigma * 1000` cut to a whole number (the reference stores them as int64).
pub fn unipc_timestep(sigma: f64) -> f32 {
    (sigma * 1000.0).trunc() as f32
}

fn lam(sigma: f64) -> f64 {
    (1.0 - sigma).ln() - sigma.ln()
}

/// `b_1, b_2` of UniPC with `B(h) = expm1(hh)` (`bh2`), `hh = -h` (data prediction): `b_i = hh * phi_{i+1}(hh) * i! / B(hh)`, built by the
/// recurrence of the reference (`h_phi_k = h_phi_k / hh - 1 / (k+1)!`).
fn b_pair(hh: f64, b_h: f64) -> [f64; 2] {
    let h_phi_1 = hh.exp_m1();
    let mut h_phi_k = h_phi_1 / hh - 1.0;
    let mut fact = 1.0f64;
    let mut b = [0.0f64; 2];
    for i in 1..=2usize {
        b[i - 1] = h_phi_k * fact / b_h;
        fact *= (i + 1) as f64;
        h_phi_k = h_phi_k / hh - 1.0 / fact;
    }
    b
}

/// The solver state of one run. Create it with `UniPc::new(unipc_sigmas(steps, shift), 2, true)` and call `step` once per model output.
pub struct UniPc {
    sigmas: Vec<f64>,
    order: usize,
    lower_order_final: bool,
    step_index: usize,
    lower_order_nums: usize,
    this_order: usize,
    /// the data predictions of the last `order` steps, oldest first
    hist: Vec<Vec<f64>>,
    last_sample: Option<Vec<f64>>,
}

impl UniPc {
    /// `sigmas` has one more value than there are steps. `order` is 1 or 2 (clamped; the reference uses 2).
    pub fn new(sigmas: Vec<f64>, order: usize, lower_order_final: bool) -> UniPc {
        assert!(sigmas.len() >= 2, "UniPC needs at least one step");
        UniPc { sigmas, order: order.clamp(1, 2), lower_order_final, step_index: 0, lower_order_nums: 0, this_order: 1, hist: Vec::new(), last_sample: None }
    }

    /// The sigma of the NEXT model call (the model must be run at this sigma).
    pub fn sigma(&self) -> f64 {
        self.sigmas[self.step_index]
    }

    pub fn steps_done(&self) -> usize {
        self.step_index
    }

    /// One step in f64: `x` is the current sample (after the first-frame blend, if any), `v` the guided velocity at `self.sigma()`.
    /// On return `x` is the sample at the next sigma.
    pub fn step64(&mut self, x: &mut [f64], v: &[f64]) {
        assert!(self.step_index + 1 < self.sigmas.len(), "UniPC: more steps than sigmas");
        assert_eq!(x.len(), v.len());
        let i = self.step_index;
        let sigma = self.sigmas[i];
        // flow prediction -> data prediction
        let m: Vec<f64> = x.iter().zip(v).map(|(xi, vi)| xi - sigma * vi).collect();
        let use_corrector = i > 0 && self.last_sample.is_some();
        if use_corrector {
            self.corrector(x, &m);
        }
        if self.hist.len() == self.order {
            self.hist.remove(0);
        }
        self.hist.push(m);
        let steps_left = self.sigmas.len() - 1 - i; // len(timesteps) - step_index
        let cap = if self.lower_order_final && !plant(3) { self.order.min(steps_left) } else { self.order };
        // warm-up: the first step has one data prediction only, the second two
        let warm = if plant(2) { self.lower_order_nums.max(1) } else { self.lower_order_nums + 1 };
        self.this_order = cap.min(warm);
        self.last_sample = Some(x.to_vec());
        self.predictor(x, self.this_order);
        if self.lower_order_nums < self.order {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
    }

    /// f32 front: converts to f64, steps, converts back.
    pub fn step(&mut self, x: &mut [f32], v: &[f32]) {
        let mut x64: Vec<f64> = x.iter().map(|&a| a as f64).collect();
        let v64: Vec<f64> = v.iter().map(|&a| a as f64).collect();
        self.step64(&mut x64, &v64);
        for (a, b) in x.iter_mut().zip(&x64) {
            *a = *b as f32;
        }
    }

    /// UniP: from the sample at `sigmas[i]` to `sigmas[i + 1]` with the last `order` data predictions (`hist.last()` is the current one).
    fn predictor(&self, x: &mut [f64], order: usize) {
        let i = self.step_index;
        let (s_s, s_t) = (self.sigmas[i], self.sigmas[i + 1]);
        let a_t = 1.0 - s_t;
        let h = lam(s_t) - lam(s_s);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = h_phi_1;
        let ratio = s_t / s_s;
        let m0 = &self.hist[self.hist.len() - 1];
        if order == 1 {
            for (xk, mk) in x.iter_mut().zip(m0) {
                *xk = ratio * *xk - a_t * h_phi_1 * mk;
            }
        } else {
            let m1 = &self.hist[self.hist.len() - 2];
            let r1 = (lam(self.sigmas[i - 1]) - lam(s_s)) / h;
            let rho_p = 0.5; // the reference special-cases order 2 with this value
            for ((xk, m0k), m1k) in x.iter_mut().zip(m0).zip(m1) {
                let d1 = (m1k - m0k) / r1;
                *xk = ratio * *xk - a_t * h_phi_1 * m0k - a_t * b_h * rho_p * d1;
            }
        }
    }

    /// UniC: recomputes the sample at `sigmas[i]` from the sample at `sigmas[i - 1]` using, in addition, the NEW data prediction `m_new`.
    /// Called before `hist` receives `m_new`, so `hist.last()` is the data prediction of step `i - 1`. `self.this_order` is still the
    /// order of the previous step.
    fn corrector(&self, x: &mut [f64], m_new: &[f64]) {
        let i = self.step_index;
        let order = self.this_order;
        let (s_t, s_s) = (self.sigmas[i], self.sigmas[i - 1]);
        let a_t = 1.0 - s_t;
        let h = lam(s_t) - lam(s_s);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = h_phi_1;
        let ratio = s_t / s_s;
        let last = self.last_sample.as_ref().expect("corrector needs the previous sample");
        let m0 = &self.hist[self.hist.len() - 1];
        let scale = if plant(1) { 0.8 } else { 1.0 };
        if order == 1 {
            let rho_last = 0.5 * scale; // the reference special-cases order 1 with 0.5
            for (((xk, lk), m0k), mn) in x.iter_mut().zip(last).zip(m0).zip(m_new) {
                let d1_t = mn - m0k;
                *xk = ratio * lk - a_t * h_phi_1 * m0k - a_t * b_h * (rho_last * d1_t);
            }
        } else {
            let m1 = &self.hist[self.hist.len() - 2];
            let r1 = (lam(self.sigmas[i - 2]) - lam(s_s)) / h;
            let b = b_pair(hh, b_h);
            // R = [[1, 1], [r1, 1]], R * rho = b
            let rho0 = (b[0] - b[1]) / (1.0 - r1);
            let rho1 = (b[0] - rho0) * scale;
            for ((((xk, lk), m0k), m1k), mn) in x.iter_mut().zip(last).zip(m0).zip(m1).zip(m_new) {
                let d1 = (m1k - m0k) / r1;
                let d1_t = mn - m0k;
                *xk = ratio * lk - a_t * h_phi_1 * m0k - a_t * b_h * (rho0 * d1 + rho1 * d1_t);
            }
        }
    }
}

/// One whole UniPC sampling step of the pipeline: guided velocity, UniPC update, first-frame blend (the twin of `sampler::step`).
pub fn step_unipc(x: &mut [f32], cond: &[f32], uncond: Option<&[f32]>, g: f32, uni: &mut UniPc, z0: Option<&[f32]>, d: LatentDims) {
    match uncond {
        Some(u) => {
            let v = cfg_combine(cond, u, g);
            uni.step(x, &v);
        }
        None => uni.step(x, cond),
    }
    if let Some(z) = z0 {
        blend_first_frame(x, z, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::videogen::sampler;

    // ---------------------------------------------------------------- an independent scalar f64 reference, paper form, own code

    /// UniPC-2 `bh2` with corrector for ONE scalar, written separately from the library: the coefficients come from the closed forms
    /// `phi` of `z = -h`, the 2x2 system is solved by row elimination, `lambda` as the log of a ratio. `x0f(x, sigma)` is the data
    /// prediction of the toy model. Returns the sample at every sigma (`sig.len()` values).
    fn ref_unipc(sig: &[f64], x_init: f64, x0f: &dyn Fn(f64, f64) -> f64, lower_order_final: bool) -> Vec<f64> {
        let n = sig.len() - 1;
        let l = |s: f64| ((1.0 - s) / s).ln();
        let mut x = x_init;
        let mut prev_x = x_init;
        let mut prev_order = 1usize;
        let mut ms: Vec<f64> = Vec::new();
        let mut out = vec![x];
        for i in 0..n {
            let m = x0f(x, sig[i]);
            if i > 0 {
                let h = l(sig[i]) - l(sig[i - 1]);
                let z = -h;
                let bh = z.exp() - 1.0;
                let m0 = ms[i - 1];
                let a_t = 1.0 - sig[i];
                let base = sig[i] / sig[i - 1] * prev_x - a_t * bh * m0;
                if prev_order == 1 {
                    x = base - a_t * bh * 0.5 * (m - m0);
                } else {
                    let r1 = (l(sig[i - 2]) - l(sig[i - 1])) / h;
                    // z * phi_{k+1}(z) in closed form
                    let zp2 = (z.exp() - 1.0 - z) / z;
                    let zp3 = (z.exp() - 1.0 - z - z * z / 2.0) / (z * z);
                    let b1 = zp2 * 1.0 / bh;
                    let b2 = zp3 * 2.0 / bh;
                    let rho1 = (b2 - r1 * b1) / (1.0 - r1);
                    let rho0 = b1 - rho1;
                    let d1 = (ms[i - 2] - m0) / r1;
                    x = base - a_t * bh * (rho0 * d1 + rho1 * (m - m0));
                }
            }
            ms.push(m);
            let mut ord = if lower_order_final { 2usize.min(n - i) } else { 2 };
            ord = ord.min(i + 1);
            prev_order = ord;
            prev_x = x;
            let h = l(sig[i + 1]) - l(sig[i]);
            let z = -h;
            let bh = z.exp() - 1.0; // -1 when the next sigma is 0 (h = +inf)
            let a_t = 1.0 - sig[i + 1];
            let base = sig[i + 1] / sig[i] * x - a_t * bh * m;
            x = if ord == 1 {
                base
            } else {
                let r1 = (l(sig[i - 1]) - l(sig[i])) / h;
                base - a_t * bh * 0.5 * ((ms[i - 1] - m) / r1)
            };
            out.push(x);
        }
        out
    }

    const TOY: (f64, f64, f64) = (0.7, -0.9, 0.5);

    /// The toy data prediction: depends on sigma only (so the exact solution of the flow ODE is known in closed form).
    fn toy_x0(s: f64) -> f64 {
        TOY.0 + TOY.1 * s + TOY.2 * s * s
    }

    /// Exact solution of `dx/dsigma = (x - X0(sigma)) / sigma` through `(s0, x_init)`: `x = C s + a - b s ln s - c s^2`.
    fn toy_exact(s: f64, s0: f64, x_init: f64) -> f64 {
        let (a, b, c) = TOY;
        let cc = (x_init - a + b * s0 * s0.ln() + c * s0 * s0) / s0;
        cc * s + a - b * s * s.ln() - c * s * s
    }

    fn linspace_sigmas(n: usize, from: f64, to: f64) -> Vec<f64> {
        (0..=n).map(|j| from + (to - from) * j as f64 / n as f64).collect()
    }

    fn unipc_toy_error(n: usize) -> f64 {
        let sig = linspace_sigmas(n, 0.8, 0.2);
        let x_init = 1.1;
        let mut u = UniPc::new(sig.clone(), 2, true);
        let mut x = [x_init];
        for _ in 0..n {
            let s = u.sigma();
            let v = [(x[0] - toy_x0(s)) / s];
            u.step64(&mut x, &v);
        }
        (x[0] - toy_exact(sig[n], 0.8, x_init)).abs()
    }

    fn euler_toy_error(n: usize) -> f64 {
        let sig = linspace_sigmas(n, 0.8, 0.2);
        let x_init = 1.1;
        let mut x = [x_init as f32];
        for j in 0..n {
            let s = sig[j];
            let v = [((x[0] as f64 - toy_x0(s)) / s) as f32];
            sampler::euler_step(&mut x, &v, s as f32, sig[j + 1] as f32);
        }
        (x[0] as f64 - toy_exact(sig[n], 0.8, x_init)).abs()
    }

    // ---------------------------------------------------------------- tests

    #[test]
    fn the_schedule_starts_at_0_999_shifted_ends_at_zero_and_gives_timestep_999() {
        // linspace(0.999, 0, 5)[..4] = .999, .74925, .4995, .24975 -> 5s/(1+4s)
        let s = unipc_sigmas(4, 5.0);
        assert_eq!(s.len(), 5);
        for (j, raw) in [0.999f64, 0.74925, 0.4995, 0.24975].iter().enumerate() {
            let want = 5.0 * raw / (1.0 + 4.0 * raw);
            assert!((s[j] - want).abs() < 1e-12, "{s:?}");
        }
        assert_eq!(s[4], 0.0);
        assert!(s[0] < 1.0, "sigma 1 would make lambda infinite");
        assert_eq!(unipc_timestep(s[0]), 999.0);
        assert!(s.windows(2).all(|w| w[0] > w[1]), "{s:?}");
        let t: Vec<f32> = s.iter().map(|&x| unipc_timestep(x)).collect();
        assert!(t.iter().all(|v| v.fract() == 0.0));
        for steps in [1u32, 2, 9, 30, 50] {
            let s = unipc_sigmas(steps, 5.0);
            assert_eq!(s.len(), steps as usize + 1);
            assert!(s.windows(2).all(|w| w[0] > w[1]));
        }
    }

    #[test]
    fn the_sampler_names_parse_and_the_default_is_euler() {
        assert_eq!(SamplerKind::default(), SamplerKind::Euler);
        assert_eq!(SamplerKind::parse("unipc"), Some(SamplerKind::UniPc));
        assert_eq!(SamplerKind::parse(" UniPC "), Some(SamplerKind::UniPc));
        assert_eq!(SamplerKind::parse("euler"), Some(SamplerKind::Euler));
        assert_eq!(SamplerKind::parse("dpm"), None);
        assert_eq!(SamplerKind::UniPc.name(), "unipc");
    }

    fn nonlinear_model(x: f64, s: f64) -> f64 {
        0.4 + 0.3 * s + 0.25 * (1.3 * x).sin() - 0.1 * x * s
    }

    fn run_lib(sig: &[f64], x_init: f64, lower_final: bool) -> Vec<f64> {
        let mut u = UniPc::new(sig.to_vec(), 2, lower_final);
        let mut x = [x_init];
        let mut out = vec![x_init];
        for _ in 0..sig.len() - 1 {
            let s = u.sigma();
            let v = [(x[0] - nonlinear_model(x[0], s)) / s];
            u.step64(&mut x, &v);
            out.push(x[0]);
        }
        out
    }

    /// Planted bugs 1 (corrector coefficient), 2 (order warm-up) and 3 (last-step rule) are caught here: every step of the library must
    /// equal the independent reference.
    #[test]
    fn every_step_equals_the_independent_f64_reference_with_a_state_dependent_model() {
        let cases: Vec<(Vec<f64>, bool)> = vec![
            (linspace_sigmas(7, 0.8, 0.2), true),
            (linspace_sigmas(2, 0.8, 0.2), true),
            (linspace_sigmas(5, 0.9, 0.3), false),
            (unipc_sigmas(6, 5.0), true), // the real schedule: ends at sigma 0
            (unipc_sigmas(2, 5.0), true),
            (unipc_sigmas(1, 5.0), true),
            (unipc_sigmas(12, 3.0), true),
        ];
        for (sig, lower_final) in cases {
            let want = ref_unipc(&sig, 0.9, &nonlinear_model, lower_final);
            let got = run_lib(&sig, 0.9, lower_final);
            assert_eq!(want.len(), got.len());
            for (j, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(a.is_finite() && (a - b).abs() < 1e-9 * (1.0 + b.abs()), "steps {} point {j}: library {a} vs reference {b}", sig.len() - 1);
            }
        }
    }

    /// A constant data prediction is integrated exactly by every order; at sigma 0 the sample IS the data prediction.
    #[test]
    fn a_constant_data_prediction_lands_exactly_on_the_data() {
        let a = 0.7f64;
        for steps in [1u32, 2, 3, 10, 30] {
            let sig = unipc_sigmas(steps, 5.0);
            let mut u = UniPc::new(sig.clone(), 2, true);
            let eps = -1.3f64;
            let mut x = [sig[0] * eps + (1.0 - sig[0]) * a];
            for i in 0..steps as usize {
                let v = [(x[0] - a) / u.sigma()];
                u.step64(&mut x, &v);
                // the straight path: x = (1 - s) a + s eps
                let want = (1.0 - sig[i + 1]) * a + sig[i + 1] * eps;
                assert!((x[0] - want).abs() < 1e-9, "steps {steps} step {i}: {} vs {want}", x[0]);
            }
            assert!((x[0] - a).abs() < 1e-9, "steps {steps}: ended at {} instead of {a}", x[0]);
        }
    }

    #[test]
    fn unipc_converges_at_order_two_and_euler_at_order_one_on_a_toy_flow_ode() {
        let ns = [8usize, 16, 32, 64, 128];
        let eu: Vec<f64> = ns.iter().map(|&n| unipc_toy_error(n)).collect();
        let ee: Vec<f64> = ns.iter().map(|&n| euler_toy_error(n)).collect();
        for w in 0..ns.len() - 1 {
            let (ru, re) = (eu[w] / eu[w + 1], ee[w] / ee[w + 1]);
            // ratio 4 = order 2 (the last, uncorrected order-1 step limits UniPC to order 2); ratio 2 = order 1
            // the bounds are analytic estimates (the h^3 terms bend the ratio at few steps); NOT run when written
            let (lo, hi, elo, ehi) = if ns[w] >= 32 { (3.3, 4.9, 1.85, 2.2) } else { (2.6, 8.5, 1.75, 2.5) };
            assert!(ru > lo && ru < hi, "UniPC error ratio {ru} for {} -> {} steps ({eu:?})", ns[w], ns[w + 1]);
            assert!(re > elo && re < ehi, "Euler error ratio {re} for {} -> {} steps ({ee:?})", ns[w], ns[w + 1]);
        }
        assert!(eu[4] < ee[4], "UniPC must be the more accurate at 128 steps: {} vs {}", eu[4], ee[4]);
        assert!(eu[4] < 1e-3, "{eu:?}");
    }

    #[test]
    fn the_f32_front_matches_the_f64_core() {
        let sig = unipc_sigmas(5, 5.0);
        let mut a = UniPc::new(sig.clone(), 2, true);
        let mut b = UniPc::new(sig, 2, true);
        let mut x32 = vec![0.3f32, -0.8, 1.2];
        let mut x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        for k in 0..5 {
            let v32: Vec<f32> = (0..3).map(|j| 0.1 * (j as f32 + 1.0) - 0.05 * k as f32).collect();
            let v64: Vec<f64> = v32.iter().map(|&v| v as f64).collect();
            a.step(&mut x32, &v32);
            b.step64(&mut x64, &v64);
            for (p, q) in x32.iter().zip(&x64) {
                assert!((*p as f64 - q).abs() < 1e-3 * (1.0 + q.abs()), "{p} vs {q}");
            }
        }
        assert!(x32.iter().all(|v| v.is_finite()));
        assert_eq!(a.steps_done(), 5);
    }

    #[test]
    fn a_unipc_step_with_a_picture_keeps_frame_zero_and_guidance_is_applied() {
        let d = LatentDims { c: 1, f: 2, h: 1, w: 2 };
        let z0 = vec![9.0f32, 9.0, 0.0, 0.0];
        let mut x = vec![9.0f32, 9.0, 1.0, 1.0];
        let mut u = UniPc::new(unipc_sigmas(3, 5.0), 2, true);
        step_unipc(&mut x, &[1.0; 4], None, 0.0, &mut u, Some(&z0), d);
        assert_eq!(&x[..2], &[9.0, 9.0], "frame 0 is the picture again");
        assert!(x[2].is_finite() && x[2] != 1.0);
        // guidance: v = uncond + g * (cond - uncond) = 1 + 3 * 1 = 4 must equal an unguided run with v = 4
        let mut g1 = vec![0.5f32, 0.5];
        let mut g2 = g1.clone();
        let dd = LatentDims { c: 1, f: 2, h: 1, w: 1 };
        let mut u1 = UniPc::new(unipc_sigmas(3, 5.0), 2, true);
        let mut u2 = UniPc::new(unipc_sigmas(3, 5.0), 2, true);
        step_unipc(&mut g1, &[2.0, 2.0], Some(&[1.0, 1.0]), 3.0, &mut u1, None, dd);
        step_unipc(&mut g2, &[4.0, 4.0], None, 0.0, &mut u2, None, dd);
        assert_eq!(g1, g2);
    }
}
