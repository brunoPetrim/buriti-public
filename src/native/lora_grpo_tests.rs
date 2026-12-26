//! Tests of A56-GRPO on the trainer (no model file, no engine). Planted bugs (`BURITI_PLANT_A56_GRPO=<n>`, test builds only), each caught:
//!   1 the weight of a position is read with the block-relative index (right for the first block only)  -> a56_hook_weights_scale_each_position_across_blocks, a56_policy_gradient_matches_finite_differences
//!   2 the weights are ignored (the hook never fires)                                                     -> a56_hook_weights_scale_each_position_across_blocks, a56_policy_gradient_matches_finite_differences
//!   3 the reference policy is the current policy (the adapter is not switched off)                       -> a56_reference_is_the_adapter_switched_off
//!   4 the gradient accumulator is not reset between calls                                                -> a56_gradient_accumulator_is_reset_every_call
//!   12 the temperature is missing in the gradient (the answers were drawn at T, the gradient at 1)        -> a56_policy_gradient_matches_finite_differences
//!   13 the generator is not given the adapter after an optimizer step                                    -> a56_the_loop_over_the_real_policy_learns_and_refreshes_the_generator
//!   14 the engine keeps the prompt computed with the old adapter                                          -> a56_the_engine_reuses_the_prompt_and_writes_the_same_answers
//!   15 an answer starts from the logits of the answer before it                                           -> the same test
//! (5, 6, 7, 8, 10 are in `grpo/api_tests.rs`.)

use super::*;
use crate::grpo::{reward::RewardSpec, RunConfig};
use std::sync::atomic::AtomicBool;

fn model(seed: u64) -> TModel<'static> {
    tmodel_from_tiny(tiny_model(&tiny(true, false, false), 2, 40, 2, seed))
}

fn hc_small() -> HeadCfg {
    HeadCfg { tile_rows: 6, group_tiles: 2, pos_block: 4, int8_fwd: false }
}

// ------------------------------------------------------------------------------------------------ the frozen copy of the old head

/// `head_masked` as it was BEFORE the hook (A56-GRPO), copied here (without the int8 branch, which these checks do not use): the strict
/// equality tests compare the new function against it, bit for bit.
fn old_head_masked(cx: Cx, hc: &HeadCfg, w: &Mat, h: &[f32], pos: &[usize], targets: &[usize], dh: &mut [f32]) -> f64 {
    let (v, k) = (w.rows, w.cols);
    let n_tot = pos.len();
    let tr = hc.tile_rows.max(1);
    let starts: Vec<usize> = (0..v).step_by(tr).collect();
    let inv_n = 1.0 / n_tot as f32;
    let pb = hc.pos_block.max(1);
    let mut loss_sum = 0f64;
    let mut start_i = 0usize;
    while start_i < n_tot {
        let end_i = (start_i + pb).min(n_tot);
        let p = end_i - start_i;
        let mut hb = vec![0f32; p * k];
        for q in 0..p {
            let row = pos[start_i + q];
            hb[q * k..(q + 1) * k].copy_from_slice(&h[row * k..(row + 1) * k]);
        }
        let tg: Vec<usize> = targets[start_i..end_i].to_vec();
        let fwd = |&r0: &usize| -> TileFwd {
            let r1 = (r0 + tr).min(v);
            let n = r1 - r0;
            let mut logits = vec![0f32; p * n];
            let mut tile = vec![0f32; n * k];
            w.dequant_rows(r0, r1, &mut tile);
            fwd_float(&hb, p, k, &tile, n, &mut logits);
            let mut mx = vec![0f32; p];
            let mut se = vec![0f32; p];
            let mut tgt = vec![f32::NEG_INFINITY; p];
            for q in 0..p {
                let row = &logits[q * n..(q + 1) * n];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                mx[q] = m;
                se[q] = row.iter().map(|l| (*l - m).exp()).sum::<f32>();
                if tg[q] >= r0 && tg[q] < r1 {
                    tgt[q] = row[tg[q] - r0];
                }
            }
            TileFwd { logits, mx, se, tgt }
        };
        let fw: Vec<TileFwd> = if cx.par { starts.par_iter().map(fwd).collect() } else { starts.iter().map(fwd).collect() };
        let mut gm = vec![f32::NEG_INFINITY; p];
        for f in &fw {
            for q in 0..p {
                gm[q] = gm[q].max(f.mx[q]);
            }
        }
        let mut gs = vec![0f64; p];
        let mut tgt = vec![f32::NEG_INFINITY; p];
        for f in &fw {
            for q in 0..p {
                gs[q] += f.se[q] as f64 * ((f.mx[q] - gm[q]) as f64).exp();
                tgt[q] = tgt[q].max(f.tgt[q]);
            }
        }
        let lse64: Vec<f64> = (0..p).map(|q| gm[q] as f64 + gs[q].ln()).collect();
        let lse32: Vec<f32> = lse64.iter().map(|&x| x as f32).collect();
        for q in 0..p {
            loss_sum += lse64[q] - tgt[q] as f64;
        }
        let groups: Vec<&[usize]> = starts.chunks(hc.group_tiles.max(1)).collect();
        let bwd = |grp: &&[usize]| -> Vec<f32> {
            let mut acc = vec![0f32; p * k];
            let mut g = vec![0f32; tr];
            for &r0 in grp.iter() {
                let r1 = (r0 + tr).min(v);
                let n = r1 - r0;
                let mut tile = vec![0f32; n * k];
                w.dequant_rows(r0, r1, &mut tile);
                let tf = &fw[r0 / tr];
                for q in 0..p {
                    let l = &tf.logits[q * n..(q + 1) * n];
                    for o in 0..n {
                        let mut pr = (l[o] - lse32[q]).exp();
                        if tg[q] == r0 + o {
                            pr -= 1.0;
                        }
                        g[o] = pr * inv_n;
                    }
                    let a = &mut acc[q * k..(q + 1) * k];
                    bwd_row(&g[..n], &tile, n, k, a);
                }
            }
            acc
        };
        let parts: Vec<Vec<f32>> = if cx.par { groups.par_iter().map(bwd).collect() } else { groups.iter().map(bwd).collect() };
        let mut blk = vec![0f32; p * k];
        for part in &parts {
            for (a, b) in blk.iter_mut().zip(part.iter()) {
                *a += *b;
            }
        }
        for q in 0..p {
            let row = pos[start_i + q];
            for (a, b) in dh[row * k..(row + 1) * k].iter_mut().zip(blk[q * k..(q + 1) * k].iter()) {
                *a += *b;
            }
        }
        start_i = end_i;
    }
    loss_sum / n_tot as f64
}

/// 12 hidden rows, 9 DISTINCT counted positions (so that each row of `dh` belongs to one position), random targets: three blocks of at most 4.
fn head_fixture() -> (TModel<'static>, Vec<f32>, usize, Vec<usize>, Vec<usize>) {
    let m = model(0x56A);
    let (k, v) = (m.head.cols, m.head.rows);
    let t_h = 12;
    let mut rng = Rng(0x56_5EED);
    let h: Vec<f32> = (0..t_h * k).map(|_| rng.f()).collect();
    let pos = vec![1usize, 2, 4, 5, 6, 8, 9, 10, 11];
    let targets: Vec<usize> = (0..pos.len()).map(|_| (rng.next() % v as u64) as usize).collect();
    (m, h, t_h, pos, targets)
}

#[test]
fn a56_hook_without_weights_or_with_ones_is_the_old_head_bit_for_bit() {
    let (m, h, t_h, pos, targets) = head_fixture();
    let hc = hc_small();
    for par in [false, true] {
        let cx = Cx { par };
        let mut dh_old = vec![0f32; h.len()];
        let loss_old = old_head_masked(cx, &hc, &m.head, &h, &pos, &targets, &mut dh_old);
        // the wrapper (what every existing caller runs)
        let mut dh_none = vec![0f32; h.len()];
        let out = head_masked(cx, &hc, &m.head, &h, t_h, &pos, &targets, &mut dh_none, 0);
        assert!(bits_equal(&dh_old, &dh_none), "no weights: dh differs from the old head (par {par})");
        assert_eq!(out.loss.to_bits(), loss_old.to_bits(), "no weights: the loss differs");
        // the hook with no weights
        let mut dh_w0 = vec![0f32; h.len()];
        let out0 = head_masked_w(cx, &hc, &m.head, &h, t_h, &pos, &targets, &mut dh_w0, 0, None);
        assert!(bits_equal(&dh_old, &dh_w0) && out0.loss.to_bits() == loss_old.to_bits());
        // every weight exactly 1.0: the same bits too
        let ones = vec![1.0f32; pos.len()];
        let mut dh_one = vec![0f32; h.len()];
        let out1 = head_masked_w(cx, &hc, &m.head, &h, t_h, &pos, &targets, &mut dh_one, 0, Some(&ones));
        assert!(bits_equal(&dh_old, &dh_one), "weights all 1: dh differs from the old head (par {par})");
        assert_eq!(out1.loss.to_bits(), loss_old.to_bits());
    }
}

#[test]
fn a56_hook_weights_scale_each_position_across_blocks() {
    let (m, h, t_h, pos, targets) = head_fixture();
    let hc = hc_small();
    let k = m.head.cols;
    let cx = Cx { par: false };
    let mut dh_old = vec![0f32; h.len()];
    let loss_old = old_head_masked(cx, &hc, &m.head, &h, &pos, &targets, &mut dh_old);
    // different weights, negative and zero ones included (a negative weight pushes the probability of the token UP)
    let weights: Vec<f32> = vec![0.5, -1.25, 2.0, 0.0, 1.5, -0.75, 0.25, 3.0, -2.0];
    let mut dh_w = vec![0f32; h.len()];
    let out = head_masked_w(cx, &hc, &m.head, &h, t_h, &pos, &targets, &mut dh_w, 0, Some(&weights));
    assert_eq!(out.loss.to_bits(), loss_old.to_bits(), "the reported loss is the plain mean cross-entropy, whatever the weights");
    // each counted position owns its row of dh (distinct positions), so row p of the weighted result is weights[q] times the old row
    for (q, &p) in pos.iter().enumerate() {
        let (a, b) = (&dh_w[p * k..(p + 1) * k], &dh_old[p * k..(p + 1) * k]);
        let want: Vec<f64> = b.iter().map(|x| *x as f64 * weights[q] as f64).collect();
        let (e, nrm) = rel(a, &want);
        if weights[q] != 0.0 {
            assert!(nrm > 1e-7, "position {q}: the check would be vacuous");
        }
        assert!(e < 1e-4, "position {q} (row {p}) is not scaled by its weight {}: relative error {e:e}", weights[q]);
    }
    // a row that is not counted stays zero
    assert!(dh_w[0..k].iter().all(|x| *x == 0.0));
    // the weights change the result at all
    assert!(!bits_equal(&dh_w, &dh_old));
}

#[test]
#[should_panic(expected = "one weight per counted position")]
fn a56_hook_refuses_the_wrong_number_of_weights() {
    let (m, h, t_h, pos, targets) = head_fixture();
    let mut dh = vec![0f32; h.len()];
    let _ = head_masked_w(Cx { par: false }, &hc_small(), &m.head, &h, t_h, &pos, &targets, &mut dh, 0, Some(&[1.0, 2.0]));
}

// ------------------------------------------------------------------------------------------------ the policy

const PROMPT: [u32; 9] = [30, 33, 5, 6, 7, 32, 34, 30, 31];
const GOOD: [u32; 4] = [8, 9, 10, 32];
const BAD: [u32; 3] = [12, 13, 32];

/// A generator that writes scripted answers: the good one (a think block and the right answer) and the bad one (a wrong answer), in turn.
struct Script {
    next: usize,
    adapters: usize,
    stops_seen: usize,
}

impl Script {
    fn new() -> Script {
        Script { next: 0, adapters: 0, stops_seen: 0 }
    }
}

impl Gen for Script {
    fn prompt_ids(&self, _prompt: &str) -> Vec<u32> {
        PROMPT.to_vec()
    }
    fn text_of(&self, ids: &[u32]) -> String {
        if ids.first() == Some(&8) {
            "<think>2 and 0</think><answer>2</answer>".to_string()
        } else {
            "<answer>3</answer>".to_string()
        }
    }
    fn end_id(&self) -> u32 {
        32
    }
    fn use_adapter(&mut self, _m: &TModel) -> Result<(), String> {
        self.adapters += 1;
        Ok(())
    }
    fn generate(&mut self, _prompt: &[u32], _max_new: usize, _temperature: f64, _rng: &mut Rng, stop: &dyn Fn() -> bool) -> Result<Vec<u32>, String> {
        if stop() {
            self.stops_seen += 1;
            return Err(CANCELLED.to_string());
        }
        let a = if self.next % 2 == 0 { GOOD.to_vec() } else { BAD.to_vec() };
        self.next += 1;
        Ok(a)
    }
}

fn task() -> Task {
    Task { id: "t0".to_string(), prompt: "what is 1 + 1?".to_string(), expected: "2".to_string() }
}

fn policy(seed: u64) -> RealPolicy<'static, Script> {
    RealPolicy::new(model(seed), Script::new(), Cx { par: false }, 16, 1, false)
}

fn ids_of_answer(answer: &[u32]) -> (Vec<u32>, usize) {
    let mut ids = PROMPT.to_vec();
    ids.extend_from_slice(answer);
    (ids, PROMPT.len())
}

#[test]
fn a56_sample_token_follows_the_temperature_and_the_uniform_number() {
    // the inverse CDF: u picks the token whose cumulative mass passes it
    let l = [1.0f32, 2.0, 1.0];
    assert_eq!(sample_token(&l, 1.0, 0.5), 1);
    assert_eq!(sample_token(&l, 0.05, 0.99), 1, "a low temperature is nearly greedy");
    assert_eq!(sample_token(&l, 1000.0, 0.1), 0, "a very high temperature is nearly uniform");
    assert_eq!(sample_token(&l, 1000.0, 0.5), 1);
    assert_eq!(sample_token(&l, 1000.0, 0.9), 2);
    assert_eq!(sample_token(&l, 1.0, 1.0), 2, "u is clamped below 1: the last token at most");
    // the frequencies of a fixed seed: p(token 1) = 3 / 4 for logits (0, ln 3)
    let lg = [0.0f32, 3f32.ln()];
    let mut rng = Rng(7);
    let n = 4000;
    let ones = (0..n).filter(|_| sample_token(&lg, 1.0, uniform(&mut rng)) == 1).count();
    let p = ones as f64 / n as f64;
    assert!((p - 0.75).abs() < 0.04, "the frequency of the likelier token is {p}, expected about 0.75");
    // at temperature 2 the same logits give p = sqrt(3) / (1 + sqrt(3))
    let mut rng = Rng(9);
    let ones = (0..n).filter(|_| sample_token(&lg, 2.0, uniform(&mut rng)) == 1).count();
    let want = 3f64.sqrt() / (1.0 + 3f64.sqrt());
    let p = ones as f64 / n as f64;
    assert!((p - want).abs() < 0.04, "at temperature 2 the frequency is {p}, expected about {want}");
}

#[test]
fn a56_token_logps_match_the_full_float_forward_and_the_temperature_divides_the_logits() {
    let mut m = model(0x7E57);
    let hc = hc_small();
    let (ids, start) = ids_of_answer(&GOOD);
    let cx = Cx { par: false };
    // the full-table reference: forward_logits (every position, the whole vocabulary; no logit scale at temperature 1), then an f64
    // log-softmax of the logits divided by the temperature
    let all1 = forward_logits(cx, &m, &ids);
    let reference = |temp: f64| -> Vec<f64> {
        (start..ids.len())
            .map(|j| {
                let row: Vec<f64> = all1[j - 1].iter().map(|x| *x as f64 / temp).collect();
                let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f64>().ln();
                row[ids[j] as usize] - lse
            })
            .collect()
    };
    let at1 = token_logps(cx, &m, &hc, &ids, start, m.scale);
    for (a, b) in at1.iter().zip(&reference(1.0)) {
        assert!((a - b).abs() < 1e-4, "T=1: {a} against {b}");
    }
    // temperature 0.7 the trainer's own way (logit_scale = T): must equal dividing the T=1 logits by 0.7
    m.c.x.logit_scale = 0.7;
    let at07 = token_logps(cx, &m, &hc, &ids, start, m.scale);
    for (a, b) in at07.iter().zip(&reference(0.7)) {
        assert!((a - b).abs() < 1e-4, "T=0.7: {a} against {b}");
    }
    assert!(at07.iter().zip(&at1).any(|(a, b)| (a - b).abs() > 1e-3), "the temperature changed nothing: the check would be vacuous");
    // the adapter switched off differs from the adapter on (the model has a non-zero adapter)
    let off = token_logps(cx, &m, &hc, &ids, start, 0.0);
    assert!(off.iter().zip(&at07).any(|(a, b)| (a - b).abs() > 1e-4), "the adapter has no effect: the check would be vacuous");
}

#[test]
fn a56_reference_is_the_adapter_switched_off() {
    let mut pol = policy(0x3F);
    let samples = pol.sample_group(&task(), 2, 0.9).expect("sampling");
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0].tokens, GOOD.to_vec());
    assert_eq!(samples[1].tokens, BAD.to_vec());
    // the reference is the base model: the same model with every B matrix zero (an independent way to switch the adapter off)
    let mut base = model(0x3F);
    base.c.x.logit_scale = pol.m.c.x.logit_scale;
    for ll in base.lora.iter_mut() {
        for x in ll.m.iter_mut().flatten() {
            x.bt.iter_mut().for_each(|v| *v = 0.0);
        }
    }
    for s in &samples {
        let (ids, start) = ids_of_answer(&s.tokens);
        let want = token_logps(Cx { par: false }, &base, &pol.hc, &ids, start, base.scale);
        assert_eq!(s.ref_logp.len(), s.tokens.len());
        assert_eq!(s.logp.len(), s.tokens.len());
        for (a, b) in s.ref_logp.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "the reference is not the base model: {a} against {b}");
        }
        // the policy (adapter on) is NOT the reference
        assert!(s.logp.iter().zip(&s.ref_logp).any(|(a, b)| (a - b).abs() > 1e-4), "the policy equals the reference: the adapter changes nothing, or the reference is the policy");
    }
    // the generator was given the adapter before the first sampling, and the end token is not part of the shown text
    assert_eq!(pol.wr.adapters, 1);
    assert_eq!(samples[0].text, "<think>2 and 0</think><answer>2</answer>");
}

fn items_for<'a>(t: &'a Task, samples: &'a [Sample], coefs: &'a [Vec<f64>]) -> Vec<WeightedAnswer<'a>> {
    samples.iter().zip(coefs).map(|(s, c)| WeightedAnswer { task: t, sample: s, coef: c }).collect()
}

#[test]
fn a56_gradient_accumulator_is_reset_every_call() {
    let mut pol = policy(0x41);
    let t = task();
    let samples = pol.sample_group(&t, 2, 1.0).unwrap();
    let coefs = vec![vec![0.3, -0.2, 0.5, 0.1], vec![-0.4, 0.2, -0.1]];
    let items = items_for(&t, &samples, &coefs);
    let g1 = pol.gradient(&items).unwrap();
    let g2 = pol.gradient(&items).unwrap();
    assert!(g1.iter().any(|x| *x != 0.0), "a zero gradient: the check would be vacuous");
    assert!(bits_equal(&g1, &g2), "the second call returned another vector: the accumulator was not reset");
}

#[test]
fn a56_policy_gradient_matches_finite_differences() {
    // the objective is S(theta) = sum_t coef_t * logp_t(theta) for two answers; the step of the trainer, through the hook with the weights of
    // `ce_weights`, must be its gradient. Temperature 0.7 (so the factor 1/T is in the check) and three position blocks (so the block index is).
    let mut pol = policy(0x5EED);
    pol.hc = HeadCfg { tile_rows: 6, group_tiles: 2, pos_block: 3, int8_fwd: false };
    let temp = 0.7;
    pol.set_temp(temp);
    let t = task();
    let samples: Vec<Sample> = [&GOOD[..], &BAD[..]].iter().map(|a| Sample { tokens: a.to_vec(), text: String::new(), logp: vec![], ref_logp: vec![] }).collect();
    let coefs = vec![vec![0.7, -0.3, 1.1, -0.9], vec![0.4, -0.6, 0.2]];
    let g = pol.gradient(&items_for(&t, &samples, &coefs)).unwrap();
    let np = g.len();
    assert_eq!(np, param_count(&pol.m.lora));
    let base = flatten_params(&pol.m.lora);
    let objective = |pol: &mut RealPolicy<Script>, p: &[f32]| -> f64 {
        load_params(&mut pol.m.lora, p).unwrap();
        let mut s = 0f64;
        for (smp, c) in samples.iter().zip(&coefs) {
            let (ids, start) = ids_of_answer(&smp.tokens);
            let lp = token_logps(Cx { par: false }, &pol.m, &pol.hc, &ids, start, pol.m.scale);
            s += lp.iter().zip(c).map(|(a, b)| a * b).sum::<f64>();
        }
        s
    };
    let eps = 4e-2f32;
    let stride = (np / 140).max(1);
    let (mut ana, mut num) = (Vec::new(), Vec::new());
    let mut j = 0usize;
    while j < np {
        let mut p = base.clone();
        p[j] = base[j] + eps;
        let up = objective(&mut pol, &p);
        p[j] = base[j] - eps;
        let dn = objective(&mut pol, &p);
        num.push((up - dn) / (2.0 * eps as f64));
        ana.push(g[j]);
        j += stride;
    }
    load_params(&mut pol.m.lora, &base).unwrap();
    let (e, nrm) = rel(&ana, &num);
    assert!(nrm > 1e-4, "the gradient is too small ({nrm:e}): the check would be vacuous");
    assert!(e <= 3e-2, "the gradient of the hook does not match the finite differences of sum(coef * logp): relative error {e:e} (norm {nrm:e})");
}

#[test]
fn a56_the_loop_over_the_real_policy_learns_and_refreshes_the_generator() {
    let mut pol = policy(0x1234);
    let t = task();
    let spec = RewardSpec::arithmetic_default();
    let cfg = RunConfig { group_size: 4, temperature: 1.0, tasks_per_step: 1, steps: 4, lr: 0.02, grpo: Default::default() };
    // the sum of the log-probabilities of the good and of the bad answer, before
    let sums = |pol: &RealPolicy<Script>| -> (f64, f64) {
        let f = |a: &[u32]| {
            let (ids, start) = ids_of_answer(a);
            token_logps(Cx { par: false }, &pol.m, &pol.hc, &ids, start, pol.m.scale).iter().sum::<f64>()
        };
        (f(&GOOD), f(&BAD))
    };
    let (g0, b0) = sums(&pol);
    let before = pol.st.p.clone();
    let cancel = AtomicBool::new(false);
    let mut seen = Vec::new();
    let stats = crate::grpo::run(&mut pol, std::slice::from_ref(&t), &spec, &cfg, &cancel, &mut |s| seen.push(s.mean_reward)).expect("the loop");
    assert_eq!(stats.len(), 4);
    assert_eq!(seen.len(), 4);
    // half of every group is the good answer: a reward of (1 + 0.5) / 2 = 0.75 on average
    assert!(stats.iter().all(|s| (s.mean_reward - 0.75).abs() < 1e-9), "{:?}", stats.iter().map(|s| s.mean_reward).collect::<Vec<_>>());
    assert_eq!(pol.st.step, 4, "one optimizer step per loop step");
    assert!(pol.st.p.iter().all(|x| x.is_finite()) && !bits_equal(&pol.st.p, &before), "the adapter did not move");
    // learning: the good answer became more likely RELATIVE to the bad one
    let (g1, b1) = sums(&pol);
    assert!((g1 - b1) > (g0 - b0) + 1e-3, "the good answer did not gain on the bad one: before {:.4}, after {:.4}", g0 - b0, g1 - b1);
    // the generator got the adapter before every sampling (4 steps, one group each, the adapter changed after every step)
    assert_eq!(pol.wr.adapters, 4, "the generator was not refreshed after the optimizer steps");
}

#[test]
fn a56_a_cancel_stops_the_sampling_and_the_gradient() {
    let flag = AtomicBool::new(false);
    let mut pol = RealPolicy::new(model(0x77), Script::new(), Cx { par: false }, 16, 1, false).with_cancel(&flag);
    let t = task();
    assert!(pol.sample_group(&t, 2, 1.0).is_ok());
    flag.store(true, Ordering::SeqCst);
    assert_eq!(pol.sample_group(&t, 2, 1.0).unwrap_err(), CANCELLED);
    assert!(pol.wr.stops_seen >= 1);
    let samples = vec![Sample { tokens: GOOD.to_vec(), text: String::new(), logp: vec![], ref_logp: vec![] }];
    let coefs = vec![vec![0.1, 0.2, 0.3, 0.4]];
    assert_eq!(pol.gradient(&items_for(&t, &samples, &coefs)).unwrap_err(), CANCELLED);
}

/// The engine as the generator (a synthetic model, no file to download): the answers of a group, which share one computed prompt, are the
/// ones a new session gives token by token with the same random numbers; another prompt and another adapter start again.
#[test]
fn a56_the_engine_reuses_the_prompt_and_writes_the_same_answers() {
    use crate::native::model::lora_tests as lt;
    let files = lt::Files::new("grpo-gen");
    let (base, ad) = (files.path("m.gguf"), files.path("ad.gguf"));
    lt::write_base(&lt::base_weights("llama", 7), lt::Q8_0, "llama", &base);
    lt::write_adapter(&lt::make_adapter(4, 8.0, 5, 0.5, &[lt::F32], false), "llama", &ad);
    let load = || crate::native::model::Model::load_with(&base, false).unwrap();
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&Gguf::open(&base).unwrap()).unwrap();
    let mut gen = EngineGen::new(load(), tok, u32::MAX, "llama".into(), files.path("work"));
    let mut plain = load();
    let fresh = |m: &crate::native::model::Model, prompt: &[u32], n: usize, rng: &mut Rng| {
        let mut s = m.new_session(prompt.len() + n + 8);
        for (i, &t) in prompt.iter().enumerate() {
            m.forward(&mut s, t, i, i + 1 == prompt.len());
        }
        let mut out = vec![sample_token(&s.logits, 0.9, uniform(rng))];
        while out.len() < n {
            m.forward(&mut s, out[out.len() - 1], prompt.len() + out.len() - 1, true);
            out.push(sample_token(&s.logits, 0.9, uniform(rng)));
        }
        out
    };
    let long: Vec<u32> = (0..45u32).map(|i| 4 + (i * 7 + 3) % 250).collect();
    let short: Vec<u32> = long[3..20].to_vec();
    let (mut a, mut b) = (Rng(99), Rng(99));
    let mut group = |gen: &mut EngineGen, plain: &crate::native::model::Model, p: &[u32]| {
        for k in 0..4 {
            let got = gen.generate(p, 12, 0.9, &mut a, &|| false).unwrap();
            assert_eq!(got, fresh(plain, p, 12, &mut b), "answer {k} of a prompt of {} tokens", p.len());
        }
    };
    group(&mut gen, &plain, &long);
    group(&mut gen, &plain, &short);
    group(&mut gen, &plain, &long);
    gen.attach(&ad).unwrap();
    assert!(plain.attach_lora(&[(ad.clone(), 1.0)]).is_empty());
    group(&mut gen, &plain, &long);
}

#[test]
fn a56_the_answer_plan_counts_the_answer_tokens_only() {
    let (ids, start) = ids_of_answer(&GOOD);
    let p = answer_plan(&ids, start, Some(vec![1.0; 4]));
    assert_eq!(p.pos, vec![8, 9, 10, 11]);
    assert_eq!(p.target, vec![8, 9, 10, 32]);
    assert_eq!(p.t_run, ids.len() - 1);
    assert_eq!(p.weights.as_ref().map(|w| w.len()), Some(4));
}

/// The real thing, on a real dense file (two steps of a tiny run in a temporary folder): `$env:BURITI_TEST_MODEL="<folder>/qwen2.5-0.5b-instruct-q4_0.gguf";
/// cargo test --bin buriti a56_grpo_real_two_steps -- --ignored --nocapture --test-threads=1` (a small model only: it is two engines and a trainer in one process).
#[test]
#[ignore]
fn a56_grpo_real_two_steps() {
    let Ok(path) = std::env::var("BURITI_TEST_MODEL") else {
        println!("set BURITI_TEST_MODEL to a dense .gguf the trainer covers (at most a few hundred MB)");
        return;
    };
    let dir = std::env::temp_dir().join(format!("buriti-grpo-real-{}", std::process::id()));
    let spec = Spec {
        model_path: std::path::PathBuf::from(path),
        tasks: crate::grpo::reward::builtin_arithmetic(3, 4),
        reward: RewardSpec::arithmetic_default(),
        cfg: RunConfig { group_size: 2, temperature: 0.9, tasks_per_step: 1, steps: 2, lr: 1e-4, grpo: Default::default() },
        max_new: 24,
        rank: 4,
        alpha: 8.0,
        seed: 1,
        out_dir: dir.join("adapter"),
        work_dir: dir.join("work"),
        ckpt_layers: true,
        threads: 0,
        min_free_mb: 0,
    };
    let flags = ChildFlags::default();
    let mut seen = 0;
    let end = run_real(&spec, &flags, &|| None, &mut |u: &Update| {
        seen += 1;
        println!("{:?} step {}/{} reward {:?}", u.phase, u.step, u.steps, u.mean_reward);
    })
    .expect("the run");
    println!("{end:?} after {seen} reports");
    assert!(dir.join("adapter").join("adapter.gguf").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}
