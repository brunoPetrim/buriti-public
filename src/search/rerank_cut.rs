//! Optional relevance cut after the reranker (ROADMAP 29, a follow-up of D227). D227 found no reliable cut on the embedding
//! score; a measurement with the reranker score (a cut near -2.8 kept 15 of 16 answer passages and cleaned 16 of 16 unrelated
//! questions) says a cut CAN work on this score. This file is only the decision, on a list of scores, so it can be tested
//! without a model. Off unless the request asks (`rerank_cut: true`, together with `rerank: true`).
//!
//! The rule, per question (no magic cut for the whole corpus except the "unrelated" floor):
//! 1. scores that are not finite (NaN, infinity) are never kept; if NO score is finite there is nothing to judge and all stay;
//! 2. if the best score is below [`UNRELATED`], the whole question is unrelated to the documents: nothing is kept;
//! 3. otherwise a passage stays when its score is at least `max - K * (max - median)`; the threshold never exceeds the maximum,
//!    so the best passage always stays, and a list of equal scores is kept whole.

/// A reranker score below this means "unrelated to the question" (measured near -2.8 on one small English corpus: not a law).
pub const UNRELATED: f32 = -2.8;
/// How far below the best score a passage may be, as a share of the distance from the best to the median.
pub const K: f32 = 0.5;

/// Test only: `BURITI_PLANT_A55_RERANK=<n>` plants defect `n` (1 = no keep-the-best floor and a threshold above the best,
/// 2 = no absolute "unrelated" rule, 3 = the comparison points the wrong way, 4 = NaN is kept, 5 = the sigmoid is not undone); never true outside tests.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A55_RERANK").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_: u32) -> bool {
    false
}

/// What to keep: `keep[i]` for score `i` (the order of the input), and how many of the input were dropped.
#[derive(Debug, PartialEq)]
pub struct Cut {
    pub keep: Vec<bool>,
    pub dropped: usize,
}

/// The entry point of the search: `probs` are the scores of `rerank::score`, which are ALWAYS a sigmoid (0..1, both engines). The rule
/// above is written for the number before the sigmoid (-2.8 is the probability 0.057), so the sigmoid is undone first. Without this step
/// the floor never fires, because no probability is below -2.8 (found 2026-12-26: the tests used raw numbers and did not see it). The ends
/// are clamped: a probability rounded to 0 is a very bad score, not a missing one.
pub fn decide_probs(probs: &[f32]) -> Cut {
    if plant(5) {
        return decide(probs);
    }
    let raw: Vec<f32> = probs
        .iter()
        .map(|&p| {
            let p = f64::from(p).clamp(1e-7, 1.0 - 1e-7); // NaN stays NaN
            (p / (1.0 - p)).ln() as f32
        })
        .collect();
    decide(&raw)
}

pub fn decide(scores: &[f32]) -> Cut {
    let all = |keep: bool| Cut { keep: vec![keep; scores.len()], dropped: if keep { 0 } else { scores.len() } };
    let mut finite: Vec<f32> = scores.iter().copied().filter(|s| s.is_finite()).collect();
    if finite.is_empty() {
        return all(true); // nothing to judge by
    }
    finite.sort_by(f32::total_cmp);
    let max = finite[finite.len() - 1];
    if max < UNRELATED && !plant(2) {
        return all(false);
    }
    let median = finite[finite.len() / 2];
    let mut thr = max - K * (max - median);
    if plant(1) {
        thr = max + 1.0;
    }
    let mut keep: Vec<bool> = scores
        .iter()
        .map(|&s| {
            if s.is_nan() {
                return plant(4);
            }
            if !s.is_finite() {
                return false;
            }
            if plant(3) {
                s <= thr
            } else {
                s >= thr
            }
        })
        .collect();
    // the best passage always stays (the threshold cannot exceed the maximum; this guards a rounding surprise)
    if !plant(1) && !keep.iter().any(|&k| k) {
        if let Some(i) = scores.iter().position(|&s| s == max) {
            keep[i] = true;
        }
    }
    let dropped = keep.iter().filter(|&&k| !k).count();
    Cut { keep, dropped }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// deterministic pseudo-random numbers in [0, 1)
    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32) / (1u64 << 24) as f32
    }

    /// 20 candidate scores where passage `at` answers the question (`answer`) and the rest are weak (-12 to -6).
    fn related(seed: &mut u64, at: usize, answer: f32) -> Vec<f32> {
        (0..20).map(|i| if i == at { answer } else { -12.0 + 6.0 * rnd(seed) }).collect()
    }

    /// 20 scores of a question the documents do not answer: all low (-12 to -4).
    fn unrelated(seed: &mut u64) -> Vec<f32> {
        (0..20).map(|_| -12.0 + 8.0 * rnd(seed)).collect()
    }

    #[test]
    fn answer_passages_stay_and_unrelated_questions_come_back_clean() {
        let mut seed = 7;
        let mut kept_answers = 0;
        for q in 0..16 {
            // 15 answers score from -2.5 to 8; the 16th is a borderline answer at -3.1, below the absolute floor
            let ans = if q == 15 { -3.1 } else { -2.5 + 10.5 * rnd(&mut seed) };
            let at = q % 20;
            let c = decide(&related(&mut seed, at, ans));
            if c.keep[at] {
                kept_answers += 1;
                assert!(c.dropped >= 10, "weak passages go too (q {q}): dropped {}", c.dropped);
            }
        }
        assert_eq!(kept_answers, 15, "the shape of the earlier measurement: 15 of 16 answer passages kept, the borderline one lost");
        for q in 0..16 {
            let c = decide(&unrelated(&mut seed));
            assert_eq!(c.dropped, 20, "unrelated question {q} must come back with no passage");
            assert!(c.keep.iter().all(|&k| !k));
        }
    }

    fn sigmoid(x: f32) -> f32 {
        (1.0 / (1.0 + (-f64::from(x)).exp())) as f32
    }

    /// The scores as the engines really give them (0..1): the same decisions as on the numbers before the sigmoid.
    #[test]
    fn a60_probabilities_are_judged_on_the_scale_of_the_rule() {
        // a question the documents do not answer: every probability is small, nothing is kept
        assert_eq!(decide_probs(&[0.05, 0.01, 0.0, 0.002]), Cut { keep: vec![false; 4], dropped: 4 });
        // all rounded to zero is still "unrelated", not "nothing to judge by"
        assert_eq!(decide_probs(&[0.0; 5]).dropped, 5);
        // an answer among weak passages; one just above and one just below the floor (0.0573)
        assert_eq!(decide_probs(&[0.01, 0.97, 0.001, 0.002]).keep, vec![false, true, false, false]);
        assert_eq!((decide_probs(&[0.058]).keep, decide_probs(&[0.056]).keep), (vec![true], vec![false]));
        // saturated at 1 and not a number
        assert_eq!(decide_probs(&[1.0, 1.0, f32::NAN, 0.001, 0.001, 0.001]).keep, vec![true, true, false, false, false, false]);
        let mut seed = 11;
        for q in 0..16 {
            for raw in [related(&mut seed, q, 4.0), unrelated(&mut seed)] {
                let probs: Vec<f32> = raw.iter().map(|&x| sigmoid(x)).collect();
                assert_eq!(decide_probs(&probs), decide(&raw), "question {q}");
            }
        }
    }

    #[test]
    fn several_answer_passages_all_stay() {
        let s = [5.0, 4.5, 4.0, -8.0, -9.0, -7.5, -8.5, -9.5];
        let c = decide(&s);
        assert_eq!(c.keep, vec![true, true, true, false, false, false, false, false]);
        assert_eq!(c.dropped, 5);
    }

    #[test]
    fn all_equal_scores_are_kept_whole() {
        let c = decide(&[1.5; 6]);
        assert_eq!(c.dropped, 0);
        assert!(c.keep.iter().all(|&k| k));
        let c = decide(&[-1.0; 4]); // equal and above the unrelated floor
        assert_eq!(c.dropped, 0);
    }

    #[test]
    fn one_passage_stays_unless_it_is_unrelated() {
        assert_eq!(decide(&[0.5]).keep, vec![true]);
        assert_eq!(decide(&[-2.7]).keep, vec![true]);
        assert_eq!(decide(&[-2.9]).keep, vec![false]);
    }

    #[test]
    fn negative_scores_work_and_the_best_always_stays() {
        let c = decide(&[-1.0, -1.05, -9.0, -1.02, -10.0]);
        assert_eq!(c.keep, vec![true, false, false, true, false]);
        let c = decide(&[-2.0, -2.5, -2.6]);
        assert!(c.keep[0], "the best one stays");
    }

    #[test]
    fn all_below_the_unrelated_floor_drops_everything() {
        let c = decide(&[-2.9, -5.0, -20.0]);
        assert_eq!(c, Cut { keep: vec![false; 3], dropped: 3 });
    }

    #[test]
    fn nan_and_infinity_are_never_kept_and_never_the_maximum() {
        let c = decide(&[f32::NAN, 3.0, -9.0, f32::INFINITY, f32::NEG_INFINITY, 2.9, -8.0, -7.0]);
        assert_eq!(c.keep, vec![false, true, false, false, false, true, false, false]);
        assert_eq!(c.dropped, 6);
        // all NaN: no information, the first stage's passages stay
        let c = decide(&[f32::NAN, f32::NAN]);
        assert_eq!(c, Cut { keep: vec![true; 2], dropped: 0 });
        // empty input does not panic
        assert_eq!(decide(&[]), Cut { keep: vec![], dropped: 0 });
    }
}
