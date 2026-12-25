//! The GRPO update as a PURE function over numbers (A55-GRPO, DS-4 step 1). No model, no tensors, f64 everywhere.
//!
//! For a group of G answers to one prompt with rewards `r_i`: `A_i = (r_i - mean) / std` (population std; a group whose std is
//! below `std_eps` gets A = 0, never a division by ~0). For every token t of answer i, with `rho = exp(logp_new - logp_old)`:
//!
//! ```text
//! surrogate = min(rho * A, clip(rho, 1-eps, 1+eps) * A)
//! kl        = r - ln r - 1,   r = exp(logp_ref - logp_new)          (the k3 estimator of KL(new || ref), always >= 0)
//! loss_it   = -surrogate + beta * kl
//! loss      = mean over groups of ( 1/G * sum_i ( 1/|o_i| * sum_t loss_it ) )
//! ```
//!
//! The function returns the scalar loss and `coef[g][i][t] = d loss / d logp_new[g][i][t]` (normalization included). That is
//! exactly what a backward pass needs: `d loss / d logits_t = coef_t * (onehot(token_t) - softmax_t)`, i.e. a cross-entropy
//! whose per-token weight is `-coef_t` (see `ce_weights`).

use super::plant;

#[derive(Clone, Copy, Debug)]
pub struct GrpoConfig {
    /// clip range of the ratio (0.2 in the papers; smaller is safer for a tiny batch)
    pub clip_eps: f64,
    /// weight of the KL term to the reference (0 = none)
    pub beta: f64,
    /// groups whose reward std is below this get zero advantage
    pub std_eps: f64,
}

impl Default for GrpoConfig {
    fn default() -> Self {
        GrpoConfig { clip_eps: 0.2, beta: 0.04, std_eps: 1e-6 }
    }
}

/// The three log-probability vectors of ONE answer, one number per generated token.
#[derive(Clone, Debug)]
pub struct TokenLogps {
    /// under the policy that sampled the answer (the "old" policy)
    pub old: Vec<f64>,
    /// under the policy being trained now (equals `old` on the first update after sampling)
    pub new: Vec<f64>,
    /// under the reference (the base model, adapter off)
    pub reference: Vec<f64>,
}

/// One group: G answers to the same prompt and their rewards.
#[derive(Clone, Debug)]
pub struct GroupData {
    pub rewards: Vec<f64>,
    pub answers: Vec<TokenLogps>,
}

#[derive(Clone, Debug)]
pub struct UpdateOut {
    pub loss: f64,
    /// `coef[group][answer][token] = d loss / d logp_new`
    pub coef: Vec<Vec<Vec<f64>>>,
    pub advantages: Vec<Vec<f64>>,
    /// mean k3 KL over all tokens
    pub mean_kl: f64,
    /// share of tokens whose clip stopped the gradient
    pub clip_fraction: f64,
    pub mean_reward: f64,
    /// share of groups with zero advantage (all rewards equal: nothing to learn from)
    pub zero_std_groups: f64,
}

/// `(r - mean) / std`; all zero when the std is below `std_eps`.
pub fn advantages(rewards: &[f64], std_eps: f64) -> Vec<f64> {
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    if std < std_eps {
        return vec![0.0; rewards.len()];
    }
    let sgn = if plant(1) { -1.0 } else { 1.0 };
    rewards.iter().map(|r| sgn * (r - mean) / std).collect()
}

/// Loss and per-token coefficients of one GRPO update. Errors: no group, a group of fewer than 2 answers (no baseline), the
/// number of rewards or logp vectors disagreeing, an empty answer, a non-finite number.
pub fn grpo_update(cfg: &GrpoConfig, groups: &[GroupData]) -> Result<UpdateOut, String> {
    if groups.is_empty() {
        return Err("no group".to_string());
    }
    let ng = groups.len() as f64;
    let mut loss = 0f64;
    let mut coef = Vec::with_capacity(groups.len());
    let mut advs = Vec::with_capacity(groups.len());
    let (mut kl_sum, mut clipped, mut tokens) = (0f64, 0usize, 0usize);
    let (mut rew_sum, mut rew_n, mut zero_groups) = (0f64, 0usize, 0usize);
    for g in groups {
        let gs = g.answers.len();
        if gs < 2 {
            return Err("a group needs at least 2 answers".to_string());
        }
        if g.rewards.len() != gs {
            return Err("the number of rewards differs from the number of answers".to_string());
        }
        if g.rewards.iter().any(|r| !r.is_finite()) {
            return Err("a reward is not finite".to_string());
        }
        let a = advantages(&g.rewards, cfg.std_eps);
        if a.iter().all(|x| *x == 0.0) {
            zero_groups += 1;
        }
        rew_sum += g.rewards.iter().sum::<f64>();
        rew_n += gs;
        // planted bug 4: the group is normalised by G - 1
        let gnorm = if plant(4) { (gs - 1) as f64 } else { gs as f64 };
        let mut gcoef = Vec::with_capacity(gs);
        for (i, ans) in g.answers.iter().enumerate() {
            let n = ans.new.len();
            if n == 0 || ans.old.len() != n || ans.reference.len() != n {
                return Err("the log-probability vectors of an answer are empty or differ in length".to_string());
            }
            if ans.new.iter().chain(ans.old.iter()).chain(ans.reference.iter()).any(|x| !x.is_finite()) {
                return Err("a log-probability is not finite".to_string());
            }
            let norm = 1.0 / (ng * gnorm * n as f64);
            let mut c = Vec::with_capacity(n);
            for t in 0..n {
                let (tok_loss, dlogp, was_clipped, kl) = token_terms(cfg, a[i], ans.new[t], ans.old[t], ans.reference[t]);
                loss += norm * tok_loss;
                c.push(norm * dlogp);
                kl_sum += kl;
                clipped += was_clipped as usize;
                tokens += 1;
            }
            gcoef.push(c);
        }
        coef.push(gcoef);
        advs.push(a);
    }
    Ok(UpdateOut {
        loss,
        coef,
        advantages: advs,
        mean_kl: kl_sum / tokens as f64,
        clip_fraction: clipped as f64 / tokens as f64,
        mean_reward: rew_sum / rew_n as f64,
        zero_std_groups: zero_groups as f64 / ng,
    })
}

/// Loss of one token, its derivative with respect to `logp_new`, whether the clip stopped the gradient, and its k3 KL.
fn token_terms(cfg: &GrpoConfig, adv: f64, new: f64, old: f64, reference: f64) -> (f64, f64, bool, f64) {
    let rho = (new - old).exp();
    let s1 = rho * adv;
    let clipped_rho = if plant(2) { rho } else { rho.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) };
    let s2 = clipped_rho * adv;
    // min(s1, s2): the gradient flows through s1 when it is the smaller (or equal) one, and is zero when the clip wins
    let (surrogate, d_sur, was_clipped) = if s1 <= s2 { (s1, rho * adv, false) } else { (s2, 0.0, true) };
    let r = (reference - new).exp();
    let kl = r - (reference - new) - 1.0;
    // d kl / d logp_new = 1 - r ; planted bug 3 flips the sign of the KL term
    let kl_sign = if plant(3) { -1.0 } else { 1.0 };
    let d_kl = 1.0 - r;
    // planted bug 6: the ratio factor is missing from the derivative
    let d_sur = if plant(6) && !was_clipped { adv } else { d_sur };
    (-surrogate + kl_sign * cfg.beta * kl, -d_sur + kl_sign * cfg.beta * d_kl, was_clipped, kl)
}

/// Per-token weights for a cross-entropy backward that already divides by the number of counted tokens `n_counted` (the
/// `head_masked` of the LoRA trainer does): `d loss / d logits_t = coef_t * (onehot - softmax) = w_t * (softmax - onehot) / n`
/// with `w_t = -coef_t * n`. The trainer's reported loss is then NOT the GRPO loss (use `UpdateOut::loss`).
pub fn ce_weights(coef: &[f64], n_counted: usize) -> Vec<f64> {
    coef.iter().map(|c| -c * n_counted as f64).collect()
}
