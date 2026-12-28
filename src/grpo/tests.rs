//! Tests of the GRPO first slice with a FAKE tabular model (no model file, no network). Planted bugs (`BURITI_PLANT_A55_GRPO=<n>`,
//! test builds only), each caught by at least one test below:
//!   1 the advantage sign is flipped                         -> hand_computed_loss_and_coefficients, the_reward_rises_on_the_synthetic_task
//!   2 the ratio is not clipped                              -> the_clip_stops_the_gradient_on_the_right_side
//!   3 the KL term has the wrong sign                        -> the_kl_term_pulls_toward_the_reference
//!   4 the group is normalised by G - 1 instead of G         -> hand_computed_loss_and_coefficients, the_clip_stops_the_gradient_on_the_right_side
//!   5 the sampler is asked for G - 1 answers                -> a_group_has_exactly_g_answers, the_reward_rises_on_the_synthetic_task
//!   6 the ratio factor is missing in the derivative         -> the_gradient_matches_finite_differences, hand_computed_loss_and_coefficients

use std::sync::atomic::AtomicBool;

use super::reward::*;
use super::update::*;
use super::*;

// ------------------------------------------------------------------------------------------------ the fake model
// A tabular softmax policy: the logits of position `pos` after token `prev` are a row of `theta` (position 0 uses the row
// `prev = V`, "start"). Vocabulary of 5 pieces, answers of 2 tokens. The best answer is a think piece then `<answer>2</answer>`.

const V: usize = 5;
const L: usize = 2;
const PIECES: [&str; V] = ["<think>1+1</think>", "<think>two</think>", "<answer>2</answer>", "<answer>3</answer>", "..."];

struct Fake {
    theta: Vec<f64>,
    reference: Vec<f64>,
    rng: u64,
    temp: f64,
}

impl Fake {
    fn new(seed: u64) -> Fake {
        let n = L * (V + 1) * V;
        Fake { theta: vec![0.0; n], reference: vec![0.0; n], rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, temp: 1.0 }
    }
    fn uni(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }
    fn randomize(&mut self) {
        for i in 0..self.theta.len() {
            self.theta[i] = self.uni() - 0.5;
            self.reference[i] = self.uni() - 0.5;
        }
    }
    fn ctx(pos: usize, prev: usize) -> usize {
        (pos * (V + 1) + prev) * V
    }
    fn probs(table: &[f64], ctx: usize, t: f64) -> Vec<f64> {
        let pos0 = ctx < (V + 1) * V; // position 0: answer pieces are not allowed (they could earn credit without a think block)
        let l: Vec<f64> = table[ctx..ctx + V].iter().enumerate().map(|(k, x)| if pos0 && k >= 2 { -1e30 } else { x / t }).collect();
        let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = l.iter().map(|x| (x - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|x| x / s).collect()
    }
    /// d (sum of coef * logp) / d theta
    fn grad(&self, items: &[WeightedAnswer]) -> Vec<f64> {
        let mut g = vec![0f64; self.theta.len()];
        for it in items {
            let mut prev = V;
            for pos in 0..L {
                let tok = it.sample.tokens[pos] as usize;
                let c = Fake::ctx(pos, prev);
                let p = Fake::probs(&self.theta, c, self.temp);
                for k in 0..V {
                    g[c + k] += it.coef[pos] * ((k == tok) as usize as f64 - p[k]) / self.temp;
                }
                prev = tok;
            }
        }
        g
    }
}

impl Sampler for Fake {
    fn sample_group(&mut self, _task: &Task, g: usize, temperature: f64) -> Result<Vec<Sample>, String> {
        self.temp = temperature;
        let mut out = Vec::new();
        for _ in 0..g {
            let (mut tokens, mut logp, mut ref_logp, mut text) = (Vec::new(), Vec::new(), Vec::new(), String::new());
            let mut prev = V;
            for pos in 0..L {
                let c = Fake::ctx(pos, prev);
                let p = Fake::probs(&self.theta, c, temperature);
                let u = self.uni();
                let (mut acc, mut tok) = (0.0, V - 1);
                for (k, pk) in p.iter().enumerate() {
                    acc += pk;
                    if u < acc {
                        tok = k;
                        break;
                    }
                }
                logp.push(p[tok].ln());
                ref_logp.push(Fake::probs(&self.reference, c, temperature)[tok].ln());
                text.push_str(PIECES[tok]);
                tokens.push(tok as u32);
                prev = tok;
            }
            out.push(Sample { tokens, text, logp, ref_logp });
        }
        Ok(out)
    }
}

impl Policy for Fake {
    fn score(&mut self, _task: &Task, s: &Sample) -> Result<Vec<f64>, String> {
        let mut prev = V;
        let mut out = Vec::new();
        for pos in 0..L {
            let tok = s.tokens[pos] as usize;
            out.push(Fake::probs(&self.theta, Fake::ctx(pos, prev), self.temp)[tok].ln());
            prev = tok;
        }
        Ok(out)
    }
    fn apply(&mut self, items: &[WeightedAnswer], lr: f64) -> Result<(), String> {
        let g = self.grad(items);
        for (t, gi) in self.theta.iter_mut().zip(g.iter()) {
            *t -= lr * gi;
        }
        Ok(())
    }
}

fn task() -> Task {
    Task { id: "t".into(), prompt: "p".into(), expected: "2".into() }
}

fn spec() -> RewardSpec {
    RewardSpec { rules: vec![RewardRule::ExactAnswer { weight: 1.0 }, RewardRule::Format { weight: 0.5 }] }
}

fn answer(old: f64, new: f64, reference: f64) -> TokenLogps {
    TokenLogps { old: vec![old], new: vec![new], reference: vec![reference] }
}

// ------------------------------------------------------------------------------------------------ rewards

#[test]
fn rewards_exact_format_and_length() {
    let t = Task { id: "a".into(), prompt: "p".into(), expected: "12".into() };
    let s = RewardSpec::arithmetic_default();
    let good = "<think>3*4</think><answer>12</answer>";
    let r = s.score(&t, good, 10);
    assert_eq!(r.parts, vec![1.0, 0.5, 0.0]);
    assert_eq!(r.total, 1.5);
    // numbers are compared as numbers
    assert_eq!(s.score(&t, "<think>x</think> <answer> 12.0 </answer>", 10).parts[0], 1.0);
    // wrong number, same format
    assert_eq!(s.score(&t, "<think>x</think><answer>13</answer>", 10).parts, vec![0.0, 0.5, 0.0]);
    // no answer tag: no credit for the answer, none for the format
    assert_eq!(s.score(&t, "12", 10).parts, vec![0.0, 0.0, 0.0]);
    // empty think block or text after the answer: not the format, but the answer still counts
    assert_eq!(s.score(&t, "<think></think><answer>12</answer>", 10).parts, vec![1.0, 0.0, 0.0]);
    assert_eq!(s.score(&t, "<think>x</think><answer>12</answer> more", 10).parts, vec![1.0, 0.0, 0.0]);
    // answer before think
    assert_eq!(s.score(&t, "<answer>12</answer><think>x</think>", 10).parts[1], 0.0);
    // length penalty: 100 tokens over, 0.001 each = 0.1; capped at 0.5
    let p = s.score(&t, good, 356).parts[2];
    assert!((p + 0.1).abs() < 1e-12, "{p}");
    assert_eq!(s.score(&t, good, 100_000).parts[2], -0.5);
}

#[test]
fn the_reward_is_data_that_can_be_shown_and_stored() {
    let s = RewardSpec::arithmetic_default();
    assert_eq!(s.describe().len(), 3);
    assert!(s.describe()[0].contains("<answer>"));
    let json = serde_json::to_string(&s).unwrap();
    let back: RewardSpec = serde_json::from_str(&json).unwrap();
    assert_eq!(back, s);
    assert!(s.validate().is_ok());
    assert!(RewardSpec { rules: vec![] }.validate().is_err());
    assert!(RewardSpec { rules: vec![RewardRule::ExactAnswer { weight: f64::NAN }] }.validate().is_err());
    assert!(RewardSpec { rules: vec![RewardRule::LengthPenalty { free_tokens: 1, per_token: -1.0, max_penalty: 1.0 }] }.validate().is_err());
}

#[test]
fn builtin_tasks_are_reproducible_and_have_numeric_answers() {
    let a = builtin_arithmetic(7, 20);
    assert_eq!(a, builtin_arithmetic(7, 20));
    assert_ne!(a, builtin_arithmetic(8, 20));
    assert!(a.iter().all(|t| t.expected.parse::<i64>().is_ok() && t.prompt.contains("<answer>")));
}

// ------------------------------------------------------------------------------------------------ the update, by hand

#[test]
fn advantages_are_standardised_and_safe_at_zero_std() {
    let a = advantages(&[1.0, 0.0], 1e-6);
    assert!((a[0] - 1.0).abs() < 1e-12 && (a[1] + 1.0).abs() < 1e-12, "{a:?}");
    let b = advantages(&[1.0, 2.0, 3.0, 4.0], 1e-6);
    assert!(b.iter().sum::<f64>().abs() < 1e-12);
    assert!((b.iter().map(|x| x * x).sum::<f64>() / 4.0 - 1.0).abs() < 1e-12);
    assert_eq!(advantages(&[0.7, 0.7, 0.7], 1e-6), vec![0.0, 0.0, 0.0]);
}

#[test]
fn hand_computed_loss_and_coefficients() {
    // G = 2, one token each, rewards 1 and 0 -> advantages +1 and -1. Answer 0 has rho = 1.1 (inside the clip), answer 1 rho = 1;
    // new == reference, so the KL term is 0.  loss = -(1/2) (1.1 * 1 + 1 * (-1)) = -0.05.
    let n0 = (0.5f64).ln() + (1.1f64).ln();
    let g = GroupData { rewards: vec![1.0, 0.0], answers: vec![answer((0.5f64).ln(), n0, n0), answer((0.5f64).ln(), (0.5f64).ln(), (0.5f64).ln())] };
    let o = grpo_update(&GrpoConfig::default(), &[g]).unwrap();
    assert!((o.loss + 0.05).abs() < 1e-12, "loss {}", o.loss);
    assert!((o.coef[0][0][0] + 0.55).abs() < 1e-12, "{:?}", o.coef);
    assert!((o.coef[0][1][0] - 0.5).abs() < 1e-12, "{:?}", o.coef);
    assert_eq!(o.clip_fraction, 0.0);
    assert!((o.mean_reward - 0.5).abs() < 1e-12);
    // the sign: raising the logp of the better answer lowers the loss (negative coefficient)
    assert!(o.coef[0][0][0] < 0.0 && o.coef[0][1][0] > 0.0);
}

#[test]
fn the_clip_stops_the_gradient_on_the_right_side() {
    let cfg = GrpoConfig::default();
    let mk = |rho: f64| {
        let o = (0.5f64).ln();
        let n = o + rho.ln();
        GroupData { rewards: vec![1.0, 0.0], answers: vec![answer(o, n, n), answer(o, n, n)] }
    };
    // rho = 1.5: A = +1 is clipped (no gradient, value 1.2); A = -1 is not (min(-1.5, -1.2) = -1.5).
    let o = grpo_update(&cfg, &[mk(1.5)]).unwrap();
    assert_eq!(o.coef[0][0][0], 0.0);
    assert!((o.coef[0][1][0] - 0.75).abs() < 1e-12, "{:?}", o.coef);
    assert!((o.loss - 0.15).abs() < 1e-12, "loss {}", o.loss);
    assert!((o.clip_fraction - 0.5).abs() < 1e-12);
    // rho = 0.5: A = +1 is not clipped (min(0.5, 0.8) = 0.5); A = -1 is (min(-0.5, -0.8) = -0.8).
    let o = grpo_update(&cfg, &[mk(0.5)]).unwrap();
    assert!((o.coef[0][0][0] + 0.25).abs() < 1e-12, "{:?}", o.coef);
    assert_eq!(o.coef[0][1][0], 0.0);
    assert!((o.loss - 0.15).abs() < 1e-12, "loss {}", o.loss);
}

#[test]
fn the_kl_term_pulls_toward_the_reference() {
    // equal rewards -> advantage 0; policy logp -1, reference logp -2 (the policy is MORE likely to say it than the base is);
    // beta = 1: k3 = r - ln r - 1 with r = exp(ref - new) = e^-1 -> k3 = e^-1; d k3 / d logp = 1 - r.
    let cfg = GrpoConfig { clip_eps: 0.2, beta: 1.0, std_eps: 1e-6 };
    let a = || answer(-1.0, -1.0, -2.0);
    let g = GroupData { rewards: vec![1.0, 1.0], answers: vec![a(), a()] };
    let o = grpo_update(&cfg, &[g]).unwrap();
    let r = (-1.0f64).exp();
    assert!((o.loss - r).abs() < 1e-12, "loss {} want {r}", o.loss);
    assert!((o.coef[0][0][0] - 0.5 * (1.0 - r)).abs() < 1e-12, "{:?}", o.coef);
    // a positive coefficient lowers logp under gradient descent: toward the reference
    assert!(o.coef[0][0][0] > 0.0);
    assert!((o.mean_kl - r).abs() < 1e-12);
    assert_eq!(o.zero_std_groups, 1.0);
    // and when new == reference nothing pulls
    let g = GroupData { rewards: vec![1.0, 1.0], answers: vec![answer(-1.0, -1.0, -1.0), answer(-1.0, -1.0, -1.0)] };
    let o = grpo_update(&cfg, &[g]).unwrap();
    assert!(o.loss.abs() < 1e-15 && o.coef[0][0][0].abs() < 1e-15);
}

#[test]
fn bad_input_is_an_error() {
    let cfg = GrpoConfig::default();
    assert!(grpo_update(&cfg, &[]).is_err());
    let one = GroupData { rewards: vec![1.0], answers: vec![answer(0.0, 0.0, 0.0)] };
    assert!(grpo_update(&cfg, &[one]).is_err());
    let bad = GroupData { rewards: vec![1.0], answers: vec![answer(0.0, 0.0, 0.0), answer(0.0, 0.0, 0.0)] };
    assert!(grpo_update(&cfg, &[bad]).is_err());
    let nan = GroupData { rewards: vec![1.0, 0.0], answers: vec![answer(0.0, f64::NAN, 0.0), answer(0.0, 0.0, 0.0)] };
    assert!(grpo_update(&cfg, &[nan]).is_err());
    let empty = GroupData { rewards: vec![1.0, 0.0], answers: vec![TokenLogps { old: vec![], new: vec![], reference: vec![] }, answer(0.0, 0.0, 0.0)] };
    assert!(grpo_update(&cfg, &[empty]).is_err());
}

#[test]
fn ce_weights_follow_the_head_convention() {
    // the trainer's head divides the cross-entropy gradient by n: d loss / d logits = w (softmax - onehot) / n  must equal coef (onehot - softmax)
    let w = ce_weights(&[-0.55, 0.5, 0.0], 4);
    assert_eq!(w, vec![2.2, -2.0, 0.0 * -4.0]);
}

#[test]
fn a_group_has_exactly_g_answers() {
    let mut f = Fake::new(1);
    let v = draw_group(&mut f, &task(), 6, 1.0).unwrap();
    assert_eq!(v.len(), 6);
    assert!(v.iter().all(|s| s.tokens.len() == L && s.logp.len() == L && s.ref_logp.len() == L));
    // a sampler that answers with another number is an error
    struct Short;
    impl Sampler for Short {
        fn sample_group(&mut self, _t: &Task, g: usize, _temp: f64) -> Result<Vec<Sample>, String> {
            Ok((0..g.saturating_sub(1)).map(|_| Sample { tokens: vec![0], text: String::new(), logp: vec![0.0], ref_logp: vec![0.0] }).collect())
        }
    }
    assert!(draw_group(&mut Short, &task(), 4, 1.0).is_err());
}

// ------------------------------------------------------------------------------------------------ gradient check (f64)

fn loss_at(f: &mut Fake, samples: &[Vec<Sample>], olds: &[Vec<Vec<f64>>], rewards: &[Vec<f64>], cfg: &GrpoConfig) -> UpdateOut {
    let mut groups = Vec::new();
    for (gi, g) in samples.iter().enumerate() {
        let mut answers = Vec::new();
        for (si, s) in g.iter().enumerate() {
            let new = f.score(&task(), s).unwrap();
            answers.push(TokenLogps { old: olds[gi][si].clone(), new, reference: s.ref_logp.clone() });
        }
        groups.push(GroupData { rewards: rewards[gi].clone(), answers });
    }
    grpo_update(cfg, &groups).unwrap()
}

#[test]
fn the_gradient_matches_finite_differences() {
    let mut f = Fake::new(42);
    f.randomize();
    let cfg = GrpoConfig { clip_eps: 0.2, beta: 0.3, std_eps: 1e-6 };
    let t = task();
    let sp = spec();
    let mut samples = Vec::new();
    let mut olds = Vec::new();
    let mut rewards = Vec::new();
    let mut k = 0usize;
    for _ in 0..4 {
        let g = draw_group(&mut f, &t, 6, 1.0).unwrap();
        // the old policy differs from the current one by a fixed offset per token: ratios 1.27, 1.13, 1, 0.887, 0.787
        let offs = [-0.24, -0.12, 0.0, 0.12, 0.24];
        let mut o = Vec::new();
        for s in &g {
            o.push(
                s.logp
                    .iter()
                    .map(|l| {
                        k += 1;
                        l + offs[k % 5]
                    })
                    .collect::<Vec<f64>>(),
            );
        }
        rewards.push(g.iter().map(|s| sp.score(&t, &s.text, s.tokens.len()).total).collect::<Vec<f64>>());
        olds.push(o);
        samples.push(g);
    }
    let out = loss_at(&mut f, &samples, &olds, &rewards, &cfg);
    assert!(out.clip_fraction > 0.0 && out.clip_fraction < 1.0, "the check needs both clipped and unclipped tokens: {}", out.clip_fraction);
    assert!(out.zero_std_groups < 1.0, "the check needs a group with a learning signal");
    assert!(out.mean_kl > 0.0);
    // analytic gradient through the coefficients
    let mut items = Vec::new();
    for (gi, g) in samples.iter().enumerate() {
        for (si, s) in g.iter().enumerate() {
            items.push(WeightedAnswer { task: &t, sample: s, coef: &out.coef[gi][si] });
        }
    }
    let ana = f.grad(&items);
    let h = 1e-5;
    let mut worst = 0f64;
    let mut checked = 0;
    for i in 0..f.theta.len() {
        let orig = f.theta[i];
        f.theta[i] = orig + h;
        let lp = loss_at(&mut f, &samples, &olds, &rewards, &cfg).loss;
        f.theta[i] = orig - h;
        let lm = loss_at(&mut f, &samples, &olds, &rewards, &cfg).loss;
        f.theta[i] = orig;
        let fd = (lp - lm) / (2.0 * h);
        let err = (fd - ana[i]).abs() / (1e-6 + ana[i].abs().max(fd.abs()));
        worst = worst.max(err);
        if ana[i] != 0.0 {
            checked += 1;
        }
        assert!(err < 1e-4, "theta[{i}]: finite difference {fd:e} analytic {:e} (rel {err:e})", ana[i]);
    }
    assert!(checked > 10, "too few non-zero gradient entries: {checked}");
    println!("grpo gradcheck: {checked} non-zero entries, worst relative error {worst:e}");
}

// ------------------------------------------------------------------------------------------------ the synthetic task

#[test]
fn the_reward_rises_on_the_synthetic_task() {
    let mut f = Fake::new(5);
    let tasks: Vec<Task> = (0..4).map(|i| Task { id: format!("t{i}"), prompt: String::new(), expected: "2".into() }).collect();
    let cfg = RunConfig {
        group_size: 8,
        temperature: 1.0,
        tasks_per_step: 4,
        steps: 80,
        lr: 4.0,
        grpo: GrpoConfig { clip_eps: 0.2, beta: 0.01, std_eps: 1e-6 },
    };
    let cancel = AtomicBool::new(false);
    let mut seen = 0usize;
    let stats = run(&mut f, &tasks, &spec(), &cfg, &cancel, &mut |_s| seen += 1).unwrap();
    assert_eq!(stats.len(), 80);
    assert_eq!(seen, 80);
    let first = stats[0].mean_reward;
    let last = stats[70..].iter().map(|s| s.mean_reward).sum::<f64>() / 10.0;
    println!("grpo synthetic task: reward step 0 {first:.3}, mean of the last 10 steps {last:.3} (best possible 1.5)");
    assert!(first < 0.7, "the start should be poor: {first}");
    assert!(last > 1.2, "the reward did not rise: {last}");
    assert!(stats.iter().all(|s| s.loss.is_finite() && s.mean_kl >= 0.0));
    // the learned policy: a think piece first, then the right answer after either
    for prev in 0..2usize {
        let p = Fake::probs(&f.theta, Fake::ctx(1, prev), 1.0);
        let best = (0..V).max_by(|a, b| p[*a].partial_cmp(&p[*b]).unwrap()).unwrap();
        assert_eq!(best, 2, "after think piece {prev} the best token should be the right answer, probs {p:?}");
    }
    let p0 = Fake::probs(&f.theta, Fake::ctx(0, V), 1.0);
    assert!(p0[0] + p0[1] > 0.8, "think pieces first: {p0:?}");
}

#[test]
fn a_cancel_stops_before_the_next_step() {
    let mut f = Fake::new(5);
    let tasks = vec![task()];
    let cfg = RunConfig { group_size: 4, temperature: 1.0, tasks_per_step: 1, steps: 50, lr: 1.0, grpo: GrpoConfig::default() };
    let cancel = AtomicBool::new(false);
    let stats = run(&mut f, &tasks, &spec(), &cfg, &cancel, &mut |s| {
        if s.step == 2 {
            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    })
    .unwrap();
    assert_eq!(stats.len(), 3);
}

#[test]
fn a_bad_config_is_refused_before_any_work() {
    let mut f = Fake::new(5);
    let base = RunConfig { group_size: 4, temperature: 1.0, tasks_per_step: 1, steps: 1, lr: 1.0, grpo: GrpoConfig::default() };
    let cancel = AtomicBool::new(false);
    for bad in [
        RunConfig { group_size: 1, ..base.clone() },
        RunConfig { group_size: 17, ..base.clone() },
        RunConfig { temperature: 0.0, ..base.clone() },
        RunConfig { lr: f64::NAN, ..base.clone() },
        RunConfig { steps: 0, ..base.clone() },
    ] {
        assert!(run(&mut f, &[task()], &spec(), &bad, &cancel, &mut |_| {}).is_err());
    }
    assert!(run(&mut f, &[], &spec(), &base, &cancel, &mut |_| {}).is_err());
}

/// The result line averages the first and the last quarter: one lucky or unlucky step does not decide it.
#[test]
fn the_result_averages_the_first_and_the_last_quarter_of_the_steps() {
    let st = |v: &[f64]| v.iter().enumerate().map(|(i, r)| StepStat { step: i, mean_reward: *r, loss: 0.0, mean_kl: 0.0, clip_fraction: 0.0, zero_std_groups: 0.0, best: None }).collect::<Vec<_>>();
    assert_eq!(ends_mean(&[]), (None, None));
    assert_eq!(ends_mean(&st(&[0.5])), (Some(0.5), Some(0.5)));
    assert_eq!(ends_mean(&st(&[0.25, 9.0, 1.0])), (Some(0.25), Some(1.0)));
    // eight steps: two each; the first step alone would say that the reward fell
    assert_eq!(ends_mean(&st(&[1.0, 0.0, 9.0, 9.0, 9.0, 9.0, 1.0, 0.75])), (Some(0.5), Some(0.875)));
}
