//! Rule-based rewards for GRPO (A55-GRPO, DS-4 step 1). A reward is NEVER a model and NEVER executes anything: it is a short list of
//! rules over the text of one answer, kept as a plain data structure (`RewardSpec`) so the screen can print it before a run
//! (`RewardSpec::describe`) and a task file can store it (serde).
//!
//! Rules: [`RewardRule::ExactAnswer`] (the text inside the answer tag equals the task's expected answer; numbers are compared as
//! numbers), [`RewardRule::Format`] (a non-empty think block, then a non-empty answer block, nothing else but spaces) and
//! [`RewardRule::LengthPenalty`] (a penalty per token above a free budget, capped). The reward of an answer is the sum of the
//! weights of the rules that hold (the length penalty is negative).

use serde::{Deserialize, Serialize};

/// One task: a prompt and the answer a checker accepts. `expected` is plain text (for arithmetic, the number).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub prompt: String,
    pub expected: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RewardRule {
    /// `weight` when the text inside `<answer>..</answer>` equals the task's expected answer. No tag = no credit.
    ExactAnswer { weight: f64 },
    /// `weight` when the text is `<think>non-empty</think>` then `<answer>non-empty</answer>` and nothing else (spaces allowed).
    Format { weight: f64 },
    /// `-min(max_penalty, per_token * max(0, tokens - free_tokens))`.
    LengthPenalty { free_tokens: usize, per_token: f64, max_penalty: f64 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardSpec {
    pub rules: Vec<RewardRule>,
}

/// The reward of one answer, with the part of each rule (same order as `RewardSpec::rules`).
#[derive(Clone, Debug, PartialEq)]
pub struct RewardParts {
    pub total: f64,
    pub parts: Vec<f64>,
}

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const ANSWER_OPEN: &str = "<answer>";
pub const ANSWER_CLOSE: &str = "</answer>";

impl RewardSpec {
    /// The default of the built-in arithmetic tasks: 1.0 for the right answer, 0.5 for the format, a small length penalty.
    pub fn arithmetic_default() -> RewardSpec {
        RewardSpec {
            rules: vec![
                RewardRule::ExactAnswer { weight: 1.0 },
                RewardRule::Format { weight: 0.5 },
                RewardRule::LengthPenalty { free_tokens: 256, per_token: 0.001, max_penalty: 0.5 },
            ],
        }
    }

    /// Checks the numbers (finite, penalty parameters not negative). A spec with no rule is refused.
    pub fn validate(&self) -> Result<(), String> {
        if self.rules.is_empty() {
            return Err("the reward has no rule".to_string());
        }
        for r in &self.rules {
            match r {
                RewardRule::ExactAnswer { weight } | RewardRule::Format { weight } => {
                    if !weight.is_finite() {
                        return Err("a reward weight is not a finite number".to_string());
                    }
                }
                RewardRule::LengthPenalty { per_token, max_penalty, .. } => {
                    if !per_token.is_finite() || !max_penalty.is_finite() || *per_token < 0.0 || *max_penalty < 0.0 {
                        return Err("the length penalty must be a finite number that is not negative".to_string());
                    }
                }
            }
        }
        Ok(())
    }

    /// Plain-language lines for the screen, shown BEFORE a run (the reward is part of the task file and the person reads it).
    pub fn describe(&self) -> Vec<String> {
        self.rules
            .iter()
            .map(|r| match r {
                RewardRule::ExactAnswer { weight } => {
                    format!("+{weight} when the text inside {ANSWER_OPEN}...{ANSWER_CLOSE} is exactly the expected answer (numbers are compared as numbers)")
                }
                RewardRule::Format { weight } => {
                    format!("+{weight} when the answer is a non-empty {THINK_OPEN}...{THINK_CLOSE} block followed by a non-empty {ANSWER_OPEN}...{ANSWER_CLOSE} block and nothing else")
                }
                RewardRule::LengthPenalty { free_tokens, per_token, max_penalty } => {
                    format!("-{per_token} for each token beyond {free_tokens}, at most -{max_penalty}")
                }
            })
            .collect()
    }

    /// The reward of `text` (`n_tokens` long) for `task`. Pure: nothing in the text is run or fetched.
    pub fn score(&self, task: &Task, text: &str, n_tokens: usize) -> RewardParts {
        let mut parts = Vec::with_capacity(self.rules.len());
        for r in &self.rules {
            let p = match r {
                RewardRule::ExactAnswer { weight } => match extract(text, ANSWER_OPEN, ANSWER_CLOSE) {
                    Some(a) if same_answer(a, &task.expected) => *weight,
                    _ => 0.0,
                },
                RewardRule::Format { weight } => {
                    if format_ok(text) {
                        *weight
                    } else {
                        0.0
                    }
                }
                RewardRule::LengthPenalty { free_tokens, per_token, max_penalty } => {
                    let over = n_tokens.saturating_sub(*free_tokens) as f64;
                    -(per_token * over).min(*max_penalty)
                }
            };
            parts.push(p);
        }
        RewardParts { total: parts.iter().sum(), parts }
    }
}

/// The text between the FIRST `open` and the first `close` after it (trimmed), if both are there.
fn extract<'a>(text: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let a = text.find(open)? + open.len();
    let b = text[a..].find(close)? + a;
    Some(text[a..b].trim())
}

/// `<think>x</think>` then `<answer>y</answer>`, x and y not empty, only spaces around and between.
fn format_ok(text: &str) -> bool {
    let t = text.trim();
    let Some(rest) = t.strip_prefix(THINK_OPEN) else { return false };
    let Some(ci) = rest.find(THINK_CLOSE) else { return false };
    if rest[..ci].trim().is_empty() {
        return false;
    }
    let rest = rest[ci + THINK_CLOSE.len()..].trim_start();
    let Some(rest) = rest.strip_prefix(ANSWER_OPEN) else { return false };
    let Some(ci) = rest.find(ANSWER_CLOSE) else { return false };
    if rest[..ci].trim().is_empty() {
        return false;
    }
    rest[ci + ANSWER_CLOSE.len()..].trim().is_empty()
}

/// Two answers are the same when both read as the same finite number, or when the trimmed texts are equal ignoring case.
pub fn same_answer(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    if let (Ok(x), Ok(y)) = (a.parse::<f64>(), b.parse::<f64>()) {
        if x.is_finite() && y.is_finite() {
            return (x - y).abs() < 1e-9;
        }
    }
    a.eq_ignore_ascii_case(b)
}

/// Small deterministic generator for the built-in tasks (no `rand` needed; the same seed gives the same tasks everywhere).
fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// `n` built-in arithmetic tasks (add, subtract, multiply with small numbers), reproducible from `seed`.
pub fn builtin_arithmetic(seed: u64, n: usize) -> Vec<Task> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            let a = (next(&mut s) % 20 + 1) as i64;
            let b = (next(&mut s) % 20 + 1) as i64;
            let (sym, v) = match next(&mut s) % 3 {
                0 => ("+", a + b),
                1 => ("-", a - b),
                _ => ("*", a * b),
            };
            Task {
                id: format!("arith-{i}"),
                prompt: format!("What is {a} {sym} {b}? Think inside {THINK_OPEN}{THINK_CLOSE}, then give only the number inside {ANSWER_OPEN}{ANSWER_CLOSE}."),
                expected: v.to_string(),
            }
        })
        .collect()
}
