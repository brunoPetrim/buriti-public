//! Step "speed": which settings are the fastest on THIS computer, with the same answer?
//!
//! One small model runs with several configurations (threads, tokens per pass of the prompt, Apple Accelerate, the wide x86 instructions,
//! speculative decoding, the GPU, llama.cpp). Every measurement is a fresh CHILD process: most switches are read once per process. The order is
//! interleaved, `A B C A | A C B A`: the plain configuration (A) opens and closes every round, so that its spread is the noise of the
//! measurement and a computer that slows down with heat is noticed instead of being read as a slower configuration. A gain is only called a gain
//! above that noise and with the SAME answer as the plain configuration.
//!
//! Safe by construction, like `variants.rs`: the child has its own temporary data folder and key, a free loopback port, one model in memory at a
//! time, a time limit, and is killed with its own handle. Nothing is saved or changed: the report only SUGGESTS settings, in words.
//! The plan (`configs`), the order and the time limits (`drive`) and the reading of the numbers (`analyze`) are plain functions tested with a fake
//! runner; `Live` is the only part that starts something.

use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::json;

use super::{a75_plant, child, clip, gpu, is_stop, llama, machine, median, model::neutral_sampler, model::ModelRef, model::Outcome, run_settings, same_threads, speed_hooks as hooks, speed_machine, Ctx, Target, ENGINE_TIMEOUT, SPEED_TEXT};
use crate::{
    config::Settings,
    helpme::{
        golden::{self, Tok},
        plan,
        report::Status,
    },
};

/// Models above this size are not used here: every measurement loads the model again.
pub const MAX_MB: u64 = 3072;
const ANSWER_TOKENS: u32 = 24;
const GEN_TOKENS: u32 = 64;
/// A gain below this is never called one, whatever the noise.
const MIN_GAIN: f64 = 0.03;
/// A drift of the log-probabilities above this before a near-tie is not rounding any more.
const MAX_DRIFT: f64 = 0.5;
/// The plain configuration this much slower at the end than at the start: the computer slowed down.
const HOT: f64 = 0.90;

/// The second half of the prompt: with `SPEED_TEXT` it makes about 500 tokens.
const MORE_TEXT: &str = "More notes, from the second meeting. The engineer measured the platform and found that the edge needs a new fence, because the old one is too low for children. \
The electrician wants to replace the cables before the walls are painted, and asked for two extra sockets next to every table, so that visitors can charge a laptop or a hearing aid. \
A retired teacher will give a reading class on Tuesday evenings, and two students offered to teach older neighbours how to send messages and photos to their families. \
The bus company agreed to move the stop closer to the entrance, but only if the pavement is repaired first. The heating will use the warm water of the swimming pool next door, \
which costs less than a new boiler and makes no noise in the quiet rooms. The school asked whether the workshop can be booked in the morning, when the hall is almost empty. \
The council will publish the costs every month on the door and on its page, and anyone may come to the next meeting, which is on the first Thursday of the month at seven. \
Finally, the name: most people prefer to keep the name of the old station, because everybody in the town already knows where it is.";

/// About 500 tokens. The number comes first, so that no two prompts share a beginning an engine could take from its cache.
pub fn long_prompt(n: usize) -> String {
    format!("{}. {}\n\n{}", n + 1, SPEED_TEXT, MORE_TEXT)
}

// ------------------------------------------------------------------------------------------------ the configurations

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Cpu,
    /// every layer on the GPU
    Gpu,
    /// this many layers on the GPU, the others on the processor
    Split(u32),
    /// llama.cpp's own server with `-ngl <n>`
    Llama(u32),
}

#[derive(Clone, Debug)]
pub struct Config {
    pub label: String,
    pub env: Vec<(&'static str, String)>,
    /// 0 = automatic
    pub threads: u32,
    pub place: Place,
    /// speculative decoding: "auto" (the default) or "off"
    pub speculative: &'static str,
    /// with the draft model of the user's settings
    pub draft: bool,
    /// the engine promises the same bits as the plain configuration (a different answer is a defect, not rounding)
    pub same_bits: bool,
    /// how a person gets this configuration, in words
    pub how: String,
}

impl Config {
    fn new(label: &str) -> Config {
        Config { label: label.to_string(), env: vec![], threads: 0, place: Place::Cpu, speculative: "auto", draft: false, same_bits: true, how: String::new() }
    }
    fn env(mut self, k: &'static str, v: &str) -> Config {
        self.env.push((k, v.to_string()));
        self
    }
    fn floats(mut self) -> Config {
        self.same_bits = false;
        self
    }
    fn how(mut self, s: &str) -> Config {
        self.how = s.to_string();
        self
    }
    fn at(mut self, p: Place) -> Config {
        self.place = p;
        self.floats()
    }
    fn is_llama(&self) -> bool {
        matches!(self.place, Place::Llama(_))
    }
    fn on_gpu(&self) -> bool {
        matches!(self.place, Place::Gpu | Place::Split(_))
    }
}

/// What decides which configurations are worth a measurement here.
#[derive(Clone, Debug)]
pub struct Facts {
    pub macos: bool,
    pub logical: usize,
    pub physical: Option<usize>,
    /// logical processors of the fast class, only when the cores are not all alike
    pub perf: Option<usize>,
    pub default_threads: usize,
    pub vnni: bool,
    pub avx512: bool,
    /// the user ticked the GPU and there is a real one
    pub gpu: bool,
    pub layers: Option<u32>,
    /// the user ticked the comparison and the package is there
    pub llama: bool,
    /// the user's settings name a draft model that exists
    pub draft: bool,
}

/// The configurations of this computer, the plain one first and then in the order in which they matter (when the time is short the last ones
/// are dropped), and a line for each one that is not worth measuring here.
pub fn configs(f: &Facts) -> (Vec<Config>, Vec<String>) {
    let mut v = vec![Config::new("default (nothing changed)")];
    let mut skipped = vec![];
    // with two kinds of cores the engine itself times both numbers at the load and picks one: the default is then not known here, and each is measured
    let mut seen = if f.perf.is_some() { vec![] } else { vec![f.default_threads] };
    let kinds = [("all logical processors", Some(f.logical)), ("fast cores only", f.perf), ("one per physical core", f.physical)];
    for (what, n) in kinds {
        let Some(n) = n.filter(|&n| n > 0) else {
            skipped.push(format!("threads, {what}: this system does not tell the number, or the cores are all alike"));
            continue;
        };
        if seen.contains(&n) && !plant(8) {
            // a75: with two kinds of cores "without a setting" is not one number (the report of a real Apple M5 said "without a setting: 10" while
            // the engine's own line of that run said "using 4")
            skipped.push(if f.perf.is_some() {
                format!("threads, {what} = {n}: already measured (without a setting the engine times {} and {} threads when the model loads and uses the faster: see the line 'Threads without a setting' above)", f.logical, f.perf.unwrap_or(0))
            } else {
                format!("threads, {what} = {n}: already measured (without a setting: {})", f.default_threads)
            });
            continue;
        }
        seen.push(n);
        let mut c = Config::new(&format!("{n} threads ({what})")).how(&format!("Settings, Threads: {n}"));
        c.threads = n as u32;
        v.push(c);
    }
    if f.macos {
        // a72: on Apple Silicon the load itself tries Apple's library and may choose it, so the default is not known here; this row forces the engine's own kernels
        v.push(Config::new("own kernels for the prompt (no trial at the load)").env(hooks::NO_MAC_TRIAL, "1").floats().how("start Buriti with BURITI_NO_MAC_TRIAL=1"));
        v.push(Config::new("Apple Accelerate, 256 tokens per pass").env(hooks::ACCELERATE, "1").floats().how("start Buriti with BURITI_ACCELERATE=1"));
        v.push(Config::new("Apple Accelerate, 512 tokens per pass").env(hooks::ACCELERATE, "1").env(hooks::PREFILL_BATCH, "512").floats().how("start Buriti with BURITI_ACCELERATE=1 BURITI_PREFILL_BATCH=512"));
        v.push(Config::new("Apple Accelerate, 128 tokens per pass").env(hooks::ACCELERATE, "1").env(hooks::PREFILL_BATCH, "128").floats().how("start Buriti with BURITI_ACCELERATE=1 BURITI_PREFILL_BATCH=128"));
        v.push(Config::new("NEON attention off").env(hooks::NO_NEON_ATTN, "1").floats().how("start Buriti with BURITI_NO_NEON_ATTN=1"));
        // a75: the default of macOS checks the first calls of every shape against the scalar code and switches the NEON attention off for the
        // process when they differ; this row keeps the NEON attention whatever the check would say, so the two rows around the default tell
        // what a switch-off costs and whether the answer changes with it
        if !a75_plant(3) {
            v.push(Config::new("NEON attention without the runtime check").env(hooks::NEON_ATTN, "1").floats().how("start Buriti with BURITI_NEON_ATTN=1"));
        }
        v.push(Config::new("weights not rearranged").env(hooks::NO_REPACK, "1").floats().how("start Buriti with BURITI_NO_REPACK=1"));
        v.push(Config::new("weights not rearranged on cores without i8mm (the default of 0.9.9)").env(hooks::ARM_REPACK_ALL, "0").floats().how("start Buriti with BURITI_ARM_REPACK_ALL=0"));
    }
    if f.gpu {
        v.push(Config::new("whole model on the GPU").at(Place::Gpu).how("Settings, Processor: GPU"));
        match f.layers.filter(|&n| n >= 2) {
            Some(n) => v.push(Config::new(&format!("{} of {n} layers on the GPU", n / 2)).at(Place::Split(n / 2)).how(&format!("Settings, Processor: GPU, Layers on the GPU: {}", n / 2))),
            None => skipped.push("model divided between the GPU and the processor: the number of layers of this file is not known".to_string()),
        }
    }
    if f.llama {
        v.push(Config::new("llama.cpp, no layer on the GPU").at(Place::Llama(0)));
        if f.macos {
            v.push(Config::new("llama.cpp on the GPU (Metal, -ngl 99)").at(Place::Llama(99)));
        }
    }
    {
        let mut c = Config::new("speculative decoding off").how("Settings, Speculative decoding: off");
        c.speculative = "off";
        v.push(c);
    }
    if f.draft {
        let mut c = Config::new("with the draft model of your settings").how("your settings already name this draft model");
        c.draft = true;
        v.push(c);
    }
    for n in ["64", "128"] {
        v.push(Config::new(&format!("{n} tokens per pass (the default is {})", hooks::DEFAULT_BATCH)).env(hooks::PREFILL_BATCH, n).how(&format!("start Buriti with BURITI_PREFILL_BATCH={n}")));
    }
    for (has, var, name) in [(f.vnni, hooks::NO_VNNI, "VNNI"), (f.avx512, hooks::NO_AVX512, "AVX-512")] {
        if has {
            v.push(Config::new(&format!("without the {name} instructions")).env(var, "1").how(&format!("start Buriti with {var}=1")));
        } else if cfg!(target_arch = "x86_64") {
            skipped.push(format!("without the {name} instructions: this processor does not have them"));
        }
    }
    (v, skipped)
}

// ------------------------------------------------------------------------------------------------ the order and the time limits

/// What one child measured.
#[derive(Clone, Debug, Default)]
pub struct Sample {
    /// from the start of the process to a loaded model
    pub load_s: f64,
    pub prompt_tokens: u64,
    pub prefill: Option<f64>,
    pub gen: Option<f64>,
    pub tokens: Vec<Tok>,
    /// where the engine said it computes
    pub on_gpu: hooks::OnGpu,
    /// what the engine wrote about its choices and about speculative decoding
    pub notes: Vec<String>,
}

#[async_trait]
pub trait Runner: Send {
    /// The memory rule and anything else that can refuse a run before it starts.
    async fn ready(&mut self, c: &Config) -> Result<(), String>;
    async fn run(&mut self, c: &Config) -> Result<Sample, String>;
    /// Ends whatever `run` left behind. Always called after `run`, also after a time limit.
    async fn end(&mut self);
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// the first run, whose length is not known yet
    pub first: Duration,
    /// the others: 5 times the first one, inside these two
    pub child_min: Duration,
    pub child_max: Duration,
    /// no new child is started after this
    pub step: Duration,
    pub rounds_min: usize,
    pub rounds_max: usize,
    /// between two children
    pub pause: Duration,
}

pub const LIMITS: Limits = Limits {
    first: Duration::from_secs(600),
    child_min: Duration::from_secs(90),
    child_max: Duration::from_secs(420),
    step: Duration::from_secs(25 * 60),
    rounds_min: 2,
    rounds_max: 3,
    pause: Duration::from_secs(2),
};

#[derive(Clone, Debug)]
pub struct Run {
    pub cfg: usize,
    pub sample: Sample,
}

#[derive(Clone, Debug, Default)]
pub struct Drive {
    /// in the order in which they happened (the warm-up run is not here)
    pub runs: Vec<Run>,
    /// a configuration that failed or did not end in time: not tried again
    pub failed: Vec<(usize, String)>,
    /// how many configurations of the list fitted the time (the plain one included)
    pub kept: usize,
    pub rounds: usize,
    /// the time ended before the rounds did
    pub cut: bool,
    pub stopped: bool,
    pub warm_s: f64,
}

/// One round: the plain configuration first and last, the others between them, in the other direction every second round.
pub fn round_order(n: usize, round: usize) -> Vec<usize> {
    let mut v = vec![0];
    if round % 2 == 0 || plant(1) {
        v.extend(1..n);
    } else {
        v.extend((1..n).rev());
    }
    if !plant(1) {
        v.push(0);
    }
    v
}

/// How many configurations fit `step` when one child takes `one` seconds: at least two (the plain one and the first of the list).
pub fn keep(n: usize, one: f64, step: f64, rounds: usize) -> usize {
    let per_round = (step / rounds.max(1) as f64 / one.max(0.001)).floor() as usize;
    // a round has one child more than configurations (the plain one twice)
    per_round.saturating_sub(1).clamp(2, n.max(2)).min(n)
}

pub async fn drive(r: &mut dyn Runner, cfgs: &[Config], lim: &Limits, say: &mut (dyn FnMut(&str) + Send)) -> Result<Drive, String> {
    let mut d = Drive::default();
    let t0 = Instant::now();
    if let Err(e) = r.ready(&cfgs[0]).await {
        return if is_stop(&e) { Ok(Drive { stopped: true, ..d }) } else { Err(e) };
    }
    say("Fastest settings: first run (it tells how long the others take)");
    match limited(r, &cfgs[0], lim.first).await {
        Ok(_) => {}
        Err(e) if is_stop(&e) => return Ok(Drive { stopped: true, ..d }),
        Err(e) => return Err(e),
    }
    let one = t0.elapsed();
    d.warm_s = one.as_secs_f64();
    let child = (one * 5).clamp(lim.child_min, lim.child_max);
    d.kept = keep(cfgs.len(), (one + lim.pause).as_secs_f64(), lim.step.as_secs_f64(), lim.rounds_min);
    let per_round = (one + lim.pause) * (d.kept as u32 + 1);
    let mut rounds = lim.rounds_min;
    while rounds < lim.rounds_max && per_round * (rounds as u32 + 1) <= lim.step {
        rounds += 1;
    }
    let total = d.kept + 1;
    say(&format!("Fastest settings: {} configurations, {rounds} rounds, about {} minutes; please do not use the computer meanwhile", d.kept, (per_round * rounds as u32).as_secs().div_ceil(60).max(1)));
    for round in 0..rounds {
        for (i, idx) in round_order(d.kept, round).into_iter().enumerate() {
            if d.failed.iter().any(|(k, _)| *k == idx) && !plant(5) {
                continue;
            }
            if t0.elapsed() > lim.step && !plant(6) {
                d.cut = true;
                return Ok(d);
            }
            tokio::time::sleep(lim.pause).await;
            say(&format!("Fastest settings: round {} of {rounds}, {} of {total}: {}", round + 1, i + 1, cfgs[idx].label));
            let res = match r.ready(&cfgs[idx]).await {
                Ok(()) => limited(r, &cfgs[idx], child).await,
                Err(e) => Err(e),
            };
            match res {
                Ok(sample) => d.runs.push(Run { cfg: idx, sample }),
                Err(e) if is_stop(&e) => {
                    d.stopped = true;
                    return Ok(d);
                }
                Err(e) => {
                    d.failed.push((idx, e.clone()));
                    if idx == 0 {
                        return Err(format!("the default configuration failed in round {}: {e}", round + 1)); // nothing left to compare with
                    }
                }
            }
        }
        d.rounds = round + 1;
    }
    Ok(d)
}

/// One child with its time limit; whatever it left is ended before this returns.
async fn limited(r: &mut dyn Runner, c: &Config, limit: Duration) -> Result<Sample, String> {
    let res = if plant(4) {
        r.run(c).await // planted: nothing ends a child that hangs
    } else {
        match tokio::time::timeout(limit, r.run(c)).await {
            Ok(x) => x,
            Err(_) => Err(format!("it did not end within {} s and was stopped", limit.as_secs().max(1))),
        }
    };
    if !plant(10) {
        r.end().await;
    }
    res
}

// ------------------------------------------------------------------------------------------------ reading the numbers

#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// the same tokens; the largest log-probability difference
    Same(f64),
    /// the first different token was a near-tie: rounding can flip it
    NearTie { at: usize, gap: f64, drift: f64 },
    Differs { at: usize, gap: Option<f64>, drift: f64 },
}

impl Answer {
    fn rank(&self) -> u8 {
        match self {
            Answer::Same(_) => 0,
            Answer::NearTie { .. } => 1,
            Answer::Differs { .. } => 2,
        }
    }
    fn drift(&self) -> f64 {
        match self {
            Answer::Same(d) => *d,
            Answer::NearTie { drift, .. } | Answer::Differs { drift, .. } => *drift,
        }
    }
    fn words(&self) -> String {
        match self {
            Answer::Same(d) if *d == 0.0 => "same".to_string(),
            Answer::Same(d) => format!("same (logprob {d:.4})"),
            Answer::NearTie { at, gap, .. } => format!("near-tie at token {at} (gap {gap:.4})"),
            Answer::Differs { at, .. } => format!("DIFFERENT at token {at}"),
        }
    }
    /// The largest log-probability difference seen, with the place of the first different token.
    fn detail(&self) -> String {
        match self {
            Answer::Same(d) => format!("the same tokens, largest log-probability difference {d:.4}"),
            Answer::NearTie { at, gap, drift } => format!("differs at token {at}, a near-tie (gap {gap:.4}); largest log-probability difference before it {drift:.4}"),
            Answer::Differs { at, gap, drift } => format!("differs at token {at}{}; largest log-probability difference before it {drift:.4}", gap.map_or(" (neither run had the other's token among its first choices)".to_string(), |g| format!(" (gap {g:.4})"))),
        }
    }
}

pub fn answer(reference: &[Tok], run: &[Tok]) -> Answer {
    let c = golden::compare_tokens("speed", reference, run);
    let drift = c.max_abs_dlogprob_before;
    match c.first_divergence {
        None => Answer::Same(drift),
        Some(at) => match c.gap {
            Some(gap) if c.near_tie && drift <= MAX_DRIFT => Answer::NearTie { at, gap, drift },
            gap => Answer::Differs { at, gap, drift },
        },
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub cfg: usize,
    pub runs: usize,
    pub load_s: Option<f64>,
    pub prefill: Option<f64>,
    pub gen: Option<f64>,
    /// how many times the plain configuration
    pub prefill_x: Option<f64>,
    pub gen_x: Option<f64>,
    /// the digest of the run `answer` comes from (`from_run`): one run, so that the digest and the comparison never contradict each other
    pub digest: String,
    /// the worst of its runs against the first plain run (`None` for llama.cpp's own row when it gave no answer)
    pub answer: Option<Answer>,
    /// every run of this configuration in the order in which it happened: the digest of its answer and how it compares with the first plain
    /// run (`None` = it gave no answer)
    pub seen: Vec<(String, Option<Answer>)>,
    /// the index in `seen` of the run `digest` and `answer` come from
    pub from_run: usize,
    /// every run of this configuration gave the same tokens
    pub agree: bool,
    pub status: Status,
    pub verdict: String,
    /// above the noise, with an accepted answer, on the own engine
    pub gain_prefill: bool,
    pub gain_gen: bool,
}

#[derive(Clone, Debug)]
pub struct Table {
    pub rows: Vec<Row>,
    /// spread of the plain configuration against itself, as a share of its median
    pub noise_prefill: f64,
    pub noise_gen: f64,
    /// the plain configuration did not give the same answer every time
    pub unstable: bool,
    pub hot: Option<String>,
}

fn nums(v: &[&Sample], f: fn(&Sample) -> Option<f64>) -> Vec<f64> {
    v.iter().filter_map(|s| f(s)).collect()
}

fn spread(v: &[f64]) -> f64 {
    let Some(m) = median(v.to_vec()).filter(|m| *m > 0.0) else { return 0.0 };
    let (lo, hi) = v.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    (hi - lo) / m
}

/// The gain that counts: above 3% and above the whole spread of the plain configuration.
fn threshold(noise: f64) -> f64 {
    if plant(3) {
        return 0.0;
    }
    noise.max(MIN_GAIN)
}

pub fn analyze(cfgs: &[Config], d: &Drive) -> Option<Table> {
    let of = |i: usize| d.runs.iter().filter(move |r| r.cfg == i).map(|r| &r.sample);
    let base: Vec<&Sample> = of(0).collect();
    let reference = &base.first()?.tokens;
    let (bp, bg) = (nums(&base, |s| s.prefill), nums(&base, |s| s.gen));
    let (noise_prefill, noise_gen) = (spread(&bp), spread(&bg));
    let (mp, mg) = (median(bp.clone()), median(bg.clone()));
    let unstable = base.iter().any(|s| golden::digest_of(&s.tokens) != golden::digest_of(reference));
    let mut rows = vec![];
    for (i, c) in cfgs.iter().enumerate() {
        let s: Vec<&Sample> = of(i).collect();
        if s.is_empty() {
            continue;
        }
        let (prefill, gen) = (median(nums(&s, |s| s.prefill)), median(nums(&s, |s| s.gen)));
        let x = |a: Option<f64>, b: Option<f64>| a.zip(b).filter(|(_, b)| *b > 0.0).map(|(a, b)| a / b);
        // a75: each run by itself. The report of a real Apple M5 printed the digest of the FIRST run next to the comparison of the WORST one, so
        // three rows showed one digest that "differs" from the default at three different tokens
        let seen: Vec<(String, Option<Answer>)> = s.iter().map(|s| (golden::digest_of(&s.tokens), (!s.tokens.is_empty()).then(|| answer(reference, &s.tokens)))).collect();
        let worst = seen.iter().enumerate().filter_map(|(k, (_, a))| a.as_ref().map(|a| (k, a))).max_by(|a, b| a.1.rank().cmp(&b.1.rank()).then(a.1.drift().total_cmp(&b.1.drift())));
        let from_run = worst.map_or(0, |(k, _)| k);
        let ans = worst.map(|(_, a)| a.clone());
        let agree = seen.iter().all(|(d, _)| *d == seen[0].0);
        let mut row = Row {
            cfg: i,
            runs: s.len(),
            load_s: median(s.iter().map(|s| s.load_s).collect()),
            prefill,
            gen,
            prefill_x: x(prefill, mp),
            gen_x: x(gen, mg),
            digest: seen[if a75_plant(1) { 0 } else { from_run }].0.clone(),
            answer: ans,
            seen,
            from_run,
            agree,
            status: Status::Pass,
            verdict: String::new(),
            gain_prefill: false,
            gain_gen: false,
        };
        // the GPU as asked: whole, or divided
        let on_gpu = s.iter().all(|s| matches!((c.place, s.on_gpu), (Place::Gpu, hooks::OnGpu::Whole) | (Place::Split(_), hooks::OnGpu::Part(..))));
        // a72 (macOS): when the load of the default or of this configuration chose Apple's library, the numbers are those of another order of sums
        let library = base.iter().chain(s.iter()).any(|s| mac_library(s));
        judge(c, &mut row, i == 0, on_gpu, library, noise_prefill, noise_gen);
        // runs that do not agree with each other are a finding of their own, whatever the worst of them says (the plain configuration has its
        // own item, `unstable`; llama.cpp is another program and is not judged)
        if i != 0 && !c.is_llama() && !row.agree && !a75_plant(2) && row.status == Status::Pass {
            row.status = Status::Finding;
        }
        rows.push(row);
    }
    // the first plain run against the last one: heat, or something else that started meanwhile
    let fell = |f: fn(&Sample) -> Option<f64>| -> Option<f64> {
        let v = nums(&base, f);
        (v.len() >= 2).then(|| v[v.len() - 1] / v[0]).filter(|r| *r < HOT && !plant(7))
    };
    let mut hot = vec![];
    for (what, r) in [("reading the prompt", fell(|s| s.prefill)), ("writing the answer", fell(|s| s.gen))] {
        if let Some(r) = r {
            hot.push(format!("{what} {:.0}% slower", (1.0 - r) * 100.0));
        }
    }
    Some(Table { rows, noise_prefill, noise_gen, unstable, hot: (!hot.is_empty()).then(|| hot.join(", ")) })
}

fn times(x: Option<f64>) -> String {
    x.map_or("?".to_string(), |x| format!("{x:.2}x"))
}

/// The verdict of one configuration: status, words, and whether it may be named as the fastest.
/// Did the engine of this run say that its load chose Apple's library for the prompt (macOS, `src/native/macauto.rs`)?
fn mac_library(s: &Sample) -> bool {
    s.notes.iter().any(|n| n.starts_with(hooks::MAC_LIBRARY_MARK))
}

/// `library`: see `mac_library`; the promise of the very same numbers does not hold against such a run.
fn judge(c: &Config, row: &mut Row, plain: bool, on_gpu: bool, library: bool, np: f64, ng: f64) {
    if plain {
        row.verdict = format!("the reference; it differs from itself by {:.0}% (prompt) and {:.0}% (answer): that is the noise", np * 100.0, ng * 100.0);
        return;
    }
    if c.is_llama() {
        // here the number that matters is the distance of the own engine
        let own = |x: Option<f64>| x.filter(|x| *x > 0.0).map_or("?".to_string(), |x| format!("{:.0}%", 100.0 / x));
        row.verdict = format!("another program, for the distance: the default of the own engine reads at {} and writes at {} of this speed", own(row.prefill_x), own(row.gen_x));
        return;
    }
    if c.on_gpu() && !on_gpu && !plant(9) {
        row.status = Status::Finding;
        row.verdict = "the engine did not say that it computes on the GPU in this way (its line is below): these are not numbers of the GPU as asked".to_string();
        return;
    }
    let above = |x: Option<f64>, n: f64| x.is_some_and(|x| x > 1.0 + threshold(n));
    let below = |x: Option<f64>, n: f64| x.is_some_and(|x| x < 1.0 / (1.0 + threshold(n)));
    let (up, ug) = (above(row.prefill_x, np), above(row.gen_x, ng));
    let (dp, dg) = (below(row.prefill_x, np), below(row.gen_x, ng));
    let speed = {
        let word = |up: bool, down: bool, x: Option<f64>| if up { format!("FASTER {}", times(x)) } else if down { format!("slower {}", times(x)) } else { format!("no difference above the noise ({})", times(x)) };
        format!("prompt {}, answer {}", word(up, dp, row.prefill_x), word(ug, dg, row.gen_x))
    };
    let same_bits = c.same_bits && !library;
    let bits_differ = same_bits && !matches!(row.answer, Some(Answer::Same(d)) if d == 0.0);
    match &row.answer {
        Some(Answer::Differs { .. }) if !plant(2) => {
            row.status = if same_bits { Status::Fail } else { Status::Finding };
            row.verdict = format!("the ANSWER IS DIFFERENT, so no speed counts here ({speed})");
        }
        None => {
            row.status = Status::Finding;
            row.verdict = format!("no answer to compare, so no speed counts here ({speed})");
        }
        _ if bits_differ && !plant(2) => {
            row.status = Status::Fail;
            row.verdict = format!("the engine promises the very same numbers here and they are not: a defect to report ({speed})");
        }
        a => {
            let tie = matches!(a, Some(Answer::NearTie { .. }));
            if row.runs < 2 {
                row.status = Status::Finding;
                row.verdict = format!("only one run, no verdict ({speed})");
                return;
            }
            row.gain_prefill = up;
            row.gain_gen = ug;
            if tie {
                row.status = Status::Finding;
                row.verdict = format!("{speed}; the answer changes at a near-tie (rounding)");
            } else {
                row.verdict = speed;
            }
        }
    }
}

/// "Fastest at reading the prompt: X, 1.40 times the default", one line per kind of speed.
pub fn best_lines(cfgs: &[Config], t: &Table) -> Vec<String> {
    let line = |what: &str, noise: f64, gain: fn(&Row) -> bool, x: fn(&Row) -> Option<f64>| {
        let best = t.rows.iter().filter(|r| gain(r)).max_by(|a, b| x(a).partial_cmp(&x(b)).unwrap_or(std::cmp::Ordering::Equal));
        match best {
            None => format!("Fastest at {what}: the default (nothing else was faster by more than the noise, {:.0}%).", threshold(noise) * 100.0),
            Some(r) => {
                let c = &cfgs[r.cfg];
                let tie = if matches!(r.answer, Some(Answer::NearTie { .. })) { " The answer changed at a near-tie: compare a few answers before keeping it." } else { "" };
                let how = if c.how.is_empty() { String::new() } else { format!(" How: {}.", c.how) };
                format!("Fastest at {what}: {}, {:.2} times the default.{how}{tie}", c.label, x(r).unwrap_or(1.0))
            }
        }
    };
    vec![line("reading the prompt", t.noise_prefill, |r| r.gain_prefill, |r| r.prefill_x), line("writing the answer", t.noise_gen, |r| r.gain_gen, |r| r.gen_x)]
}

/// The table, one line per configuration.
pub fn table_lines(cfgs: &[Config], t: &Table) -> Vec<String> {
    let num = |x: Option<f64>| x.map_or("?".to_string(), |x| format!("{x:.1}"));
    let mut v = vec![format!("{:<42} {:>4} {:>7} {:>9} {:>7} {:>9} {:>7}  {}", "configuration", "runs", "load s", "prompt/s", "x", "answer/s", "x", "answer against the default")];
    for r in &t.rows {
        let ans = r.answer.as_ref().map_or("none".to_string(), Answer::words);
        v.push(format!("{:<42} {:>4} {:>7} {:>9} {:>7} {:>9} {:>7}  {ans}", cfgs[r.cfg].label, r.runs, num(r.load_s), num(r.prefill), times(r.prefill_x), num(r.gen), times(r.gen_x)));
    }
    v
}

/// At most this many lines of the engine's choices are kept of one child (a75: 8 cut the load line of a Mac whose check switched the attention off).
const NOTES_MAX: usize = 10;

/// The lines of the child's log worth keeping: what the engine chose and the counters of speculative decoding (the last of each kind).
pub fn pick_notes(log: &str) -> Vec<String> {
    const CHOICES: [&str; 12] = ["kernels", "GPU", "Accelerate", "attention", "threads", "AVX", "VNNI", "layers on", "draft model", "MTP", "switched off", "fell back"];
    let mut out: Vec<String> = vec![];
    let mut spec: Vec<String> = vec![];
    for l in log.lines().filter_map(|l| l.find("[native]").map(|i| l[i + 8..].trim())) {
        if l.contains(hooks::SPEC_MARK) {
            // one line per kind ("speculative:", "draft model:"): the last one belongs to the timed answer
            let kind = l.split(':').next().unwrap_or("").to_string();
            spec.retain(|s| !s.starts_with(&kind));
            spec.push(clip(l, 200));
        } else if CHOICES.iter().any(|w| l.contains(w)) && out.len() < NOTES_MAX {
            let l = clip(l, 200);
            if !out.contains(&l) {
                out.push(l);
            }
        }
    }
    out.extend(spec);
    out
}

// ------------------------------------------------------------------------------------------------ the real runner

struct Live<'a> {
    ctx: &'a Ctx,
    m: ModelRef,
    saved: Settings,
    child: Option<tokio::process::Child>,
    llama_up: bool,
    n: usize,
}

impl Live<'_> {
    fn settings(&self, c: &Config) -> Settings {
        let mut s = Settings {
            engine_kind: "native".into(),
            processor: if c.on_gpu() { "gpu".into() } else { "cpu".into() },
            gpu_device: "best".into(),
            model_path: self.m.path.to_string_lossy().into_owned(),
            ctx_size: 2048,
            idle_unload: "never".into(),
            threads: c.threads,
            speculative: c.speculative.into(),
            draft_model: if c.draft { self.saved.draft_model.clone() } else { String::new() },
            ..Settings::default()
        };
        if let Place::Split(n) = c.place {
            hooks::set_gpu_layers(&mut s, n);
        }
        s
    }

    /// Starts a child instance and waits until its model is loaded. Returns where it answers and the path of its log.
    async fn start_child(&mut self, c: &Config) -> Result<(Target, PathBuf), String> {
        self.n += 1;
        let up = child::start(self.ctx, &format!("speed-{}", self.n), Some(&self.settings(c)), &c.env, &mut self.child).await?;
        Ok((up.target, up.log))
    }

    /// llama-server through the program's own engine manager (the package of the comparison step), one model in memory.
    async fn start_llama(&mut self, ngl: u32) -> Result<Target, String> {
        let mut s = run_settings(&self.saved, "llama", "cpu", &self.m.setting_model, &self.m.setting_path);
        s.engine_port = crate::config::free_local_port(18090);
        s.ctx_size = 2048;
        s.threads = same_threads(self.saved.threads);
        s.gpu_layers = ngl;
        s.llama_opts = Default::default();
        self.llama_up = true;
        self.ctx.start_model(s, ENGINE_TIMEOUT).await?;
        let (port, secret) = crate::server::active(&self.ctx.st).await.child_endpoint().ok_or_else(|| "the engine did not say where llama-server listens".to_string())?;
        Ok(Target { base: format!("http://127.0.0.1:{port}"), key: Some(secret) })
    }
}

#[async_trait]
impl Runner for Live<'_> {
    async fn ready(&mut self, _c: &Config) -> Result<(), String> {
        if self.ctx.job.stopped() {
            return Err(super::STOPPED.to_string());
        }
        let need = ram_needed_mb(self.m.size);
        let mut free = 0;
        // the memory of the child before this one may take a moment to come back
        for _ in 0..6 {
            free = machine::basic(&self.ctx.st).ram_free_mb;
            if free >= need {
                return Ok(());
            }
            if self.ctx.job.sleep(Duration::from_secs(2)).await {
                return Err(super::STOPPED.to_string());
            }
        }
        Err(format!("only {free} MB of memory are free and {need} MB are needed: not started"))
    }

    async fn run(&mut self, c: &Config) -> Result<Sample, String> {
        let t0 = Instant::now();
        let mut extra = neutral_sampler();
        let (target, log) = match c.place {
            Place::Llama(ngl) => {
                extra["cache_prompt"] = json!(false);
                (self.start_llama(ngl).await?, None)
            }
            _ => {
                let (t, l) = self.start_child(c).await?;
                (t, Some(l))
            }
        };
        let mut s = Sample { load_s: t0.elapsed().as_secs_f64(), ..Default::default() };
        // the answer first (it also warms the process up), then the timed request with another prompt of the same length
        s.tokens = self.ctx.chat(&target, &long_prompt(0), ANSWER_TOKENS, 5, Some(extra.clone())).await?.tokens;
        let sp = self.ctx.speed_round(&target, &long_prompt(1), GEN_TOKENS, Some(extra)).await?;
        s.prompt_tokens = sp.prompt_tokens;
        s.prefill = sp.prefill_tps();
        s.gen = sp.gen_tps();
        if let Some(p) = log {
            let text = std::fs::read_to_string(p).unwrap_or_default();
            s.on_gpu = hooks::on_gpu(&text);
            s.notes = pick_notes(&text);
        }
        Ok(s)
    }

    async fn end(&mut self) {
        if let Some(mut c) = self.child.take() {
            gpu::kill(&mut c).await;
        }
        if std::mem::take(&mut self.llama_up) {
            self.ctx.stop_engine().await;
        }
    }
}

/// Memory that must be free before a child starts: the file, a quarter more for the rearranged copies, and room for the system.
pub fn ram_needed_mb(size_bytes: u64) -> u64 {
    size_bytes / 1_048_576 * 5 / 4 + 768
}

// ------------------------------------------------------------------------------------------------ the step

/// Seconds the first run took the last time, for the estimate of the plan (0 = never run since the program started).
static LAST_ONE_SECS: AtomicU64 = AtomicU64::new(0);

/// What the page needs: how many configurations there are and about how long one run takes (measured the last time, or a rule of thumb: a
/// load, two prompts of about 500 tokens and about 90 tokens of answer on a small model).
pub fn plan_json(gpu: bool, model_ok: bool) -> serde_json::Value {
    let f = |gpu: bool, llama: bool| facts(gpu, llama, Some(2), false);
    let n = |gpu: bool, llama: bool| configs(&f(gpu, llama)).0.len();
    let base = n(false, false);
    let last = LAST_ONE_SECS.load(Ordering::Relaxed);
    json!({
        "available": model_ok,
        "configs": base,
        "gpu_configs": if gpu { n(true, false) - base } else { 0 },
        "llama_configs": n(false, true) - base,
        "rounds": LIMITS.rounds_min,
        "seconds_per_run": if last > 0 { last } else { 30 },
        "measured": last > 0,
        "max_minutes": LIMITS.step.as_secs() / 60,
    })
}

fn facts(gpu: bool, llama: bool, layers: Option<u32>, draft: bool) -> Facts {
    let c = hooks::cores();
    let (vnni, avx512) = hooks::x86_wide();
    Facts { macos: cfg!(target_os = "macos"), logical: c.logical, physical: c.physical, perf: c.perf_logical, default_threads: hooks::default_threads(), vnni, avx512, gpu, layers, llama, draft }
}

/// The model to measure: the smallest one the battery has just tested; without one, the smallest installed GGUF that fits.
async fn choose_model(ctx: &Ctx, done: &[(ModelRef, Outcome)]) -> Option<ModelRef> {
    let small = |m: &ModelRef| m.size / 1_048_576 <= MAX_MB;
    if let Some((m, _)) = done.iter().filter(|(m, o)| o.loaded && small(m)).min_by_key(|(m, _)| m.size) {
        return Some(m.clone());
    }
    plan::installed(&ctx.st).await.into_iter().filter(|i| i.fits != "nofit" && small(&i.model)).min_by_key(|i| i.model.size).map(|i| i.model)
}

pub async fn run(ctx: &Ctx, done: &[(ModelRef, Outcome)], saved: &Settings) {
    let j = &ctx.job;
    j.step("speed", "Fastest settings of this computer");
    j.touch("speed");
    let Some(m) = choose_model(ctx, done).await else {
        j.item("speed", Status::Skipped, "fastest settings", &format!("no GGUF model of up to {MAX_MB} MB that fits the memory is installed or was tested"), None);
        return;
    };
    ctx.stop_engine().await;
    let g = Some(m.name.as_str());
    for l in speed_machine::block(ctx).await {
        j.line("speed", &l);
    }
    let gpu_real = j.opts.gpu && {
        let d = crate::gpu::discover_isolated().await;
        crate::gpu::select::select_adapter(&d.adapters, &crate::gpu::select::AdapterSelector::parse("best")).is_ok_and(|i| !d.adapters[i].software)
    };
    let llama_ok = j.opts.llama
        && match llama::ensure_package(ctx).await {
            Ok(true) => true,
            Ok(false) => return, // stopped
            Err(e) => {
                j.line("speed", &format!("llama.cpp is not part of this measurement: {}", clip(&e, 200)));
                false
            }
        };
    let draft = !saved.draft_model.is_empty() && std::path::Path::new(&saved.draft_model).is_file();
    let f = facts(gpu_real, llama_ok, hooks::layers_of(&m.path), draft);
    let (cfgs, skipped) = configs(&f);
    j.line("speed", &format!("Model: {} ({} MB). Every measurement is a new process: load, an answer of {ANSWER_TOKENS} tokens to a prompt of about 500 (compared with the answer of the default), then another prompt of the same length with {GEN_TOKENS} tokens of answer (timed). Plain greedy sampling. The default runs at the start and at the end of every round and the others between them, in the other direction every second round.", m.name, m.size / 1_048_576));

    let mut live = Live { ctx, m: m.clone(), saved: saved.clone(), child: None, llama_up: false, n: 0 };
    let mut say = |s: &str| j.step("speed", s);
    let res = drive(&mut live, &cfgs, &LIMITS, &mut say).await;
    live.end().await;
    let d = match res {
        Ok(d) => d,
        Err(e) => {
            j.item("speed", Status::Fail, "fastest settings", &clip(&e, 300), g);
            return;
        }
    };
    if d.warm_s > 0.0 {
        LAST_ONE_SECS.store(d.warm_s.ceil() as u64, Ordering::Relaxed);
    }
    report(ctx, &cfgs, &skipped, &d, g);
    if gpu_real && !j.stopped() {
        for l in hooks::gpu_kernel_lines().await {
            j.line("speed", &format!("GPU kernels, {}", clip(&l, 200)));
        }
    }
    for l in speed_machine::power_lines() {
        j.line("speed", &format!("After the measurement. {l}"));
    }
}

fn report(ctx: &Ctx, cfgs: &[Config], skipped: &[String], d: &Drive, g: Option<&str>) {
    let j = &ctx.job;
    if d.stopped {
        j.line("speed", "Stopped by the user: what follows is what had been measured.");
    }
    if d.cut {
        j.line("speed", &format!("The time limit of {} minutes ended the step after {} complete rounds.", LIMITS.step.as_secs() / 60, d.rounds));
    }
    let Some(t) = analyze(cfgs, d) else {
        j.item("speed", Status::Skipped, "fastest settings", "nothing was measured", g);
        return;
    };
    for l in best_lines(cfgs, &t).into_iter().chain(table_lines(cfgs, &t)) {
        j.line("speed", &l);
    }
    // a72 (macOS): which way the load of the default chose for the prompt, with the times of its trial
    if let Some(n) = d.runs.iter().rev().filter(|r| r.cfg == 0).flat_map(|r| r.sample.notes.iter()).find(|n| n.starts_with("prompt on this Mac")) {
        j.line("speed", &format!("What the default chose when it loaded: {n}. Each run is a new program with an empty data folder, so each one ran this trial again."));
    }
    j.line("speed", &threads_line(hooks::default_threads(), &d.runs.iter().filter(|r| r.cfg == 0).map(|r| &r.sample).collect::<Vec<_>>()));
    j.line("speed", &format!("Prompt of {} tokens. Noise (the default against itself, {} runs): prompt {:.0}%, answer {:.0}%. A difference counts from {:.0}% and {:.0}%.", d.runs[0].sample.prompt_tokens, t.rows[0].runs, t.noise_prefill * 100.0, t.noise_gen * 100.0, threshold(t.noise_prefill) * 100.0, threshold(t.noise_gen) * 100.0));
    if let Some(h) = &t.hot {
        j.line("speed", &format!("WARNING: at the end the default was slower than at the start ({h}): the computer got hot or something else was running. Read the numbers with care, or run this step again after a rest."));
    }
    if t.unstable {
        j.item("speed", Status::Fail, "the default answers the same every time", "two runs of the default gave different answers", g);
    }
    for r in &t.rows {
        let c = &cfgs[r.cfg];
        j.item("speed", r.status, &c.label, &format!("{}; {}", r.verdict, answer_words(r)), g);
        if let Some(d) = disagreement(r) {
            if r.cfg == 0 || c.is_llama() {
                // the plain configuration has its own item above; llama.cpp is another program and is not judged
                j.line("speed", &format!("{}: {d}", c.label));
            } else {
                j.item("speed", Status::Finding, &format!("{}: its runs against each other", c.label), &d, g);
            }
        }
    }
    for (i, e) in &d.failed {
        j.item("speed", Status::Finding, &cfgs[*i].label, &clip(e, 240), g);
    }
    for (i, c) in cfgs.iter().enumerate() {
        let runs: Vec<&Sample> = d.runs.iter().filter(|r| r.cfg == i).map(|r| &r.sample).collect();
        let from = t.rows.iter().find(|r| r.cfg == i).map_or(0, |r| r.from_run);
        for l in engine_lines(&c.label, &runs, from) {
            j.line("speed", &l);
        }
    }
    for c in cfgs.iter().skip(d.kept.max(1)) {
        j.line("speed", &format!("not measured, {}: there was no time for it (one run takes {:.0} s here)", c.label, d.warm_s));
    }
    for s in skipped {
        j.line("speed", &format!("not measured, {s}"));
    }
    if cfgs.iter().any(|c| c.is_llama()) {
        j.line("speed", "llama.cpp: started by the program's own engine manager with the same number of threads. With no layer on the GPU a package that has a GPU back end (the one of macOS) may still send large products to it, and on macOS it uses Apple's library for the prompt. It is another engine: its answer may differ and is not judged here.");
    }
    j.line("speed", "Nothing was changed: these are suggestions. One model and one prompt length: a larger model or a longer conversation can behave differently.");
}

/// The part of an item about the answer: one digest and one comparison, both of the SAME run, or, when the runs of this configuration did not
/// give the same tokens, the words that say so (the runs one by one are then an item of their own, `disagreement`).
pub fn answer_words(r: &Row) -> String {
    let cmp = if r.cfg == 0 { String::new() } else { r.answer.as_ref().map_or(String::new(), |a| format!("; {}", a.detail())) };
    if r.agree || a75_plant(2) {
        return format!("answer digest {}{cmp}", r.digest);
    }
    format!("the runs of this setting did not agree with each other; run {} of {} (the one furthest from the default): answer digest {}{cmp}", r.from_run + 1, r.seen.len(), r.digest)
}

/// When the runs of one configuration did not all give the same tokens: every run with its own digest and its own comparison with the default.
pub fn disagreement(r: &Row) -> Option<String> {
    if r.agree || a75_plant(2) {
        return None;
    }
    let runs: Vec<String> = r.seen.iter().enumerate().map(|(k, (d, a))| format!("run {}: digest {d}, {}", k + 1, a.as_ref().map_or("no answer".to_string(), Answer::words))).collect();
    Some(format!("the runs of this setting did not agree with each other ({}). Each run is a new process: when the engine lines below differ from run to run (the threads it chose, Apple's library or its own kernels, a kernel switched off), that is the reason, and the speeds of this row are then a mix of two ways of running", runs.join("; ")))
}

/// What the engine of one run chose by the clock or by a check, in a few words: the choices that can differ between two runs of the SAME
/// configuration (`None` = its log named none of them).
pub fn choices(s: &Sample) -> Option<String> {
    let mut v: Vec<String> = vec![];
    if let Some(n) = s.notes.iter().find_map(|n| hooks::threads_chosen(n)) {
        v.push(format!("{n} threads chosen"));
    }
    if let Some(n) = s.notes.iter().find(|n| n.starts_with("prompt on this Mac")) {
        v.push(if n.starts_with(hooks::MAC_LIBRARY_MARK) { "Apple's library for the prompt".to_string() } else { "own kernels for the prompt".to_string() });
    }
    // only a kernel that was on and went off in the middle (the row that asks for the scalar attention has it off from the start, every time)
    if s.notes.iter().any(|n| n.to_lowercase().contains("switched off")) {
        v.push("a kernel switched off by its runtime check".to_string());
    }
    (!v.is_empty()).then(|| v.join(", "))
}

/// The engine lines of one configuration: those of the run the digest and the comparison come from (`from`, an index into `runs`), and, when
/// the runs did not all make the same choices at the load, one line that names the choices of each run.
pub fn engine_lines(label: &str, runs: &[&Sample], from: usize) -> Vec<String> {
    let mut out = vec![];
    // the run of the comparison; without notes there (llama.cpp, or a log that could not be read) the last run that has some
    let pick = runs.get(from).filter(|s| !s.notes.is_empty()).map(|s| (from, *s)).or_else(|| runs.iter().enumerate().rev().find(|(_, s)| !s.notes.is_empty()).map(|(k, s)| (k, *s)));
    if let Some((k, s)) = pick {
        for n in &s.notes {
            out.push(if runs.len() > 1 { format!("engine, {label} (run {} of {}): {n}", k + 1, runs.len()) } else { format!("engine, {label}: {n}") });
        }
    }
    let all: Vec<Option<String>> = runs.iter().map(|s| choices(s)).collect();
    if all.iter().any(|c| *c != all[0]) {
        let list: Vec<String> = all.iter().enumerate().map(|(k, c)| format!("run {}: {}", k + 1, c.as_deref().unwrap_or("nothing named"))).collect();
        out.push(format!("engine, {label}: the runs did NOT make the same choices when they loaded ({}); the speeds of this row are a mix of them", list.join("; ")));
    }
    out
}

/// "Threads without a setting": what the engine really used in the runs of the plain configuration. With two kinds of cores it times both
/// numbers at every load and its line says which one it took (`hooks::threads_chosen`); only without such a line is it the number the
/// program computes (`configured`).
pub fn threads_line(configured: usize, plain: &[&Sample]) -> String {
    let chosen: Vec<u32> = plain.iter().filter_map(|s| s.notes.iter().find_map(|n| hooks::threads_chosen(n))).collect();
    if chosen.is_empty() || a75_plant(7) {
        return format!("Threads without a setting: {configured} (the engine's log of the default named no choice of its own).");
    }
    let mut kinds = chosen.clone();
    kinds.sort_unstable();
    kinds.dedup();
    let list = chosen.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ");
    if kinds.len() == 1 {
        format!("Threads without a setting: {} in every run of the default that said so ({} of {}): the engine timed two numbers of threads when the model loaded and its line 'two kinds of cores' gives the times.", kinds[0], chosen.len(), plain.len())
    } else {
        format!("Threads without a setting: NOT the same in every run of the default ({list}, in the order of the runs): the engine times two numbers of threads at every load and the two were close, so the default is a mix of both and its noise includes that choice.")
    }
}

/// Test-only, `BURITI_PLANT_A68_MEASURE=<n>`: 1 the default is not measured at both ends and the order never turns, 2 a different answer is called a
/// gain, 3 the noise is ignored, 4 nothing ends a child that hangs, 5 a configuration that failed is tried again, 6 the time limit of the step is
/// ignored, 7 a computer that slows down is not reported, 8 the same number of threads is measured twice, 9 processor numbers are taken for the
/// GPU's, 10 the child is not ended after its run. Never true outside tests.
fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A68_MEASURE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[cfg(test)]
#[path = "speed_tests.rs"]
mod tests;
