//! The two honest verdicts the page shows BEFORE a clip starts: how long it will take (in words) and whether it fits in memory. Both are
//! ESTIMATES. The work of a clip is arithmetic from the model's published sizes (the Wan 2.2 study, section 4). The SPEED it is divided by
//! is calibrated (a76) with the only two runs of the engine on the real weights that exist, ONE RUN EACH (`MEASURED_SLOW`, an old 2-core
//! laptop, and `MEASURED_FAST`, a 4-processor server machine): the verdict is the range between them, scaled to the logical processors of
//! this computer. It is not a measurement of this computer. Before a76 the time was a lower bound from an ASSUMED 50 GFLOP/s per core,
//! which promised the default clip in a fraction of the 75 minutes it really took on the laptop.

use serde_json::{json, Value};

use super::catalog::{parse_size, VidEntry};
use super::sampler::latent_frames;

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_VIDVERDICT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// Test-only: `BURITI_PLANT_A76_VIDTIME=<n>` plants defect `n` in the calibrated time estimate (read once per process). 1 = the old
/// assumption of 50 GFLOP/s per processor is used instead of the measured runs, 2 = the speed is not scaled to the processors of the
/// computer, 3 = the slow and the fast measured runs are swapped, 4 = the decoder is timed at the speed of the transformer. Never true
/// outside tests.
fn time_plant(n: u32) -> bool {
    static P: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    cfg!(test) && *P.get_or_init(|| std::env::var("BURITI_PLANT_A76_VIDTIME").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}

/// What the verdict assumed per logical processor before a76 (GFLOP/s). Kept only as the planted defect 1 and for the test that shows how
/// far it was from the measured runs.
pub const ASSUMED_GFLOPS_PER_CORE: f64 = 50.0;
/// The prompt length assumed for the text encoder (tokens), per prompt.
pub const ASSUMED_PROMPT_TOKENS: f64 = 60.0;

/// One run of the product default (Wan 2.2 TI2V-5B Q4_K_M, 480x256, 9 frames, 30 Euler steps, guidance 5: two forwards of 360 video
/// tokens per step) on the real weights. ONE RUN EACH: these are two points, not a benchmark, and both machines have 4 logical processors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub what: &'static str,
    /// logical processors of the machine (what `available_parallelism` gives there)
    pub threads: f64,
    /// seconds of one sampling step (two forwards of the transformer)
    pub step_s: f64,
    /// seconds of the decoder (9 frames of 480x256)
    pub vae_s: f64,
    /// seconds of the whole clip
    pub total_s: f64,
}

/// The development laptop (i7-7500U, 2 cores and 4 threads, a processor of 2016 that runs at a reduced clock), 2027-01-01: 4488 s.
pub const MEASURED_SLOW: Measured = Measured { what: "an old 2-core laptop (i7-7500U, 4 threads)", threads: 4.0, step_s: 137.0, vae_s: 323.0, total_s: 4488.0 };
/// A GitHub Linux x86-64 machine with 4 processors (the workflow validate-video), 2027-01-01: 1376 s.
pub const MEASURED_FAST: Measured = Measured { what: "a 4-processor server machine", threads: 4.0, step_s: 40.5, vae_s: 152.5, total_s: 1376.0 };

/// The work of the measured condition by the arithmetic of `work`: one step (two forwards of 360 tokens of the 5B transformer) and the
/// decoder of 9 frames of 480x256, in FLOP. A test keeps both equal to `work` on the catalog entry.
pub const REF_STEP_FLOP: f64 = 6.346_742e12;
pub const REF_VAE_FLOP: f64 = 1.725_235_2e13;

/// The speed a clip is divided by, in GFLOP/s of the whole computer by the arithmetic of `work` (NOT a hardware figure: it folds in
/// everything the arithmetic does not count, float attention and normalisation, memory, the clock the machine really runs at).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speed {
    /// the transformer (the text encoder is timed with it: it was 1% of the measured runs)
    pub dit_gflops: f64,
    /// the decoder
    pub vae_gflops: f64,
}

/// The speed of a measured machine, scaled to `threads` logical processors. The scaling with the number of processors is a straight
/// line through ONE point per machine (both have 4): unproved, and optimistic on machines with many processors.
pub fn speed_of(m: &Measured, threads: f64) -> Speed {
    let scale = if time_plant(2) { 1.0 } else { threads.max(1.0) / m.threads.max(1.0) };
    let dit = REF_STEP_FLOP / m.step_s / 1e9 * scale;
    let vae = if time_plant(4) { dit } else { REF_VAE_FLOP / m.vae_s / 1e9 * scale };
    Speed { dit_gflops: dit, vae_gflops: vae }
}

/// The two speeds of the verdict for a computer with `threads` logical processors: (slow, fast). `given` (the diagnostic
/// `BURITI_CPU_GFLOPS`, a number typed by the owner for the transformer) replaces both; the decoder keeps the ratio of the slow run.
pub fn speeds_for(threads: f64, given: Option<f64>) -> (Speed, Speed) {
    if let Some(g) = given {
        let r = speed_of(&MEASURED_SLOW, MEASURED_SLOW.threads);
        let s = Speed { dit_gflops: g, vae_gflops: g * r.vae_gflops / r.dit_gflops };
        return (s, s);
    }
    if time_plant(1) {
        let g = ASSUMED_GFLOPS_PER_CORE * threads.max(1.0);
        let s = Speed { dit_gflops: g, vae_gflops: g };
        return (s, s);
    }
    let (slow, fast) = (speed_of(&MEASURED_SLOW, threads), speed_of(&MEASURED_FAST, threads));
    if time_plant(3) {
        (fast, slow)
    } else {
        (slow, fast)
    }
}

/// The speeds used by the verdict on THIS computer and where they come from: `"given"` (`BURITI_CPU_GFLOPS`, diagnostic) or
/// `"calibrated"` (the two measured runs scaled to the logical processors this process may use).
pub fn machine_speeds() -> (Speed, Speed, &'static str) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2) as f64;
    let given = std::env::var("BURITI_CPU_GFLOPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|g| g.is_finite() && *g > 0.0);
    let (slow, fast) = speeds_for(threads, given);
    (slow, fast, if given.is_some() { "given" } else { "calibrated" })
}

/// The transformer speed of the cautious (slow) end and its source: what the catalog shows as `cpu_gflops`.
pub fn cpu_gflops() -> (f64, &'static str) {
    let (slow, _, source) = machine_speeds();
    (slow.dit_gflops, source)
}

/// The work of one clip in FLOP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Work {
    pub tokens: u64,
    pub latent_frames: u64,
    pub text: f64,
    pub dit: f64,
    pub vae: f64,
}

/// FLOP of one DiT forward over `n` tokens: per token and block `2 * (4 d^2 + 2 d^2 + 2 d ffn)` (self-attention q,k,v,o; cross-attention
/// q,o; feed-forward) plus the attention products `4 n d` per token and block.
pub fn forward_flop(e: &VidEntry, n: u64) -> f64 {
    let (d, f, l) = (e.arch.dim as f64, e.arch.ffn as f64, e.arch.layers as f64);
    let n = n as f64;
    let linear = 2.0 * (6.0 * d * d + 2.0 * d * f) * l * n;
    let attention = if plant(1) { 0.0 } else { 4.0 * d * l * n * n };
    linear + attention
}

pub fn work(e: &VidEntry, width: u32, height: u32, frames: u32, steps: u32, guided: bool) -> Work {
    let lat = latent_frames(frames, e.arch.frames_per_latent) as u64;
    let tokens = lat * (width / e.arch.token_stride.max(1)) as u64 * (height / e.arch.token_stride.max(1)) as u64;
    let forwards = steps as f64 * if guided && !plant(2) { 2.0 } else { 1.0 };
    let prompts = if guided { 2.0 } else { 1.0 };
    Work {
        tokens,
        latent_frames: lat,
        text: e.arch.text_gflop_per_token * 1e9 * ASSUMED_PROMPT_TOKENS * prompts,
        dit: forward_flop(e, tokens) * forwards,
        vae: e.arch.vae_mflop_per_voxel * 1e6 * width as f64 * height as f64 * frames as f64,
    }
}

/// How long a clip takes, in seconds per part, at a speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeVerdict {
    pub text_s: f64,
    pub dit_s: f64,
    pub vae_s: f64,
    pub total_s: f64,
}

pub fn time_verdict(w: &Work, s: &Speed) -> TimeVerdict {
    let (g, gv) = ((s.dit_gflops * 1e9).max(1.0), (s.vae_gflops * 1e9).max(1.0));
    let (text_s, dit_s, vae_s) = (w.text / g, w.dit / g, w.vae / gv);
    TimeVerdict { text_s, dit_s, vae_s, total_s: text_s + dit_s + vae_s }
}

/// `minutes` (under an hour), `hours` (under a day), `days` (up to two weeks) or `hopeless` (more).
pub fn class_of(total_s: f64) -> &'static str {
    if total_s < 3600.0 {
        "minutes"
    } else if total_s < 86_400.0 {
        "hours"
    } else if total_s <= 14.0 * 86_400.0 {
        "days"
    } else {
        "hopeless"
    }
}

/// A rounded duration in English words ("about 35 minutes").
pub fn fmt_duration(s: f64) -> String {
    let s = s.max(0.0);
    let plural = |n: u64, w: &str| if n == 1 { format!("{n} {w}") } else { format!("{n} {w}s") };
    if s < 90.0 {
        plural(s.round().max(1.0) as u64, "second")
    } else if s < 3600.0 {
        plural((s / 60.0).round() as u64, "minute")
    } else if s < 48.0 * 3600.0 {
        let h = s / 3600.0;
        if h < 10.0 {
            let r = (h * 10.0).round() / 10.0;
            if r.fract() == 0.0 {
                plural(r as u64, "hour")
            } else {
                format!("{r:.1} hours")
            }
        } else {
            plural(h.round() as u64, "hour")
        }
    } else {
        plural((s / 86_400.0).round() as u64, "day")
    }
}

/// The estimated progress of a running job in 0..1 from the share of each part (`text`, `dit`, `vae`) and the report `step` of `steps`.
pub fn fraction_done(v: &TimeVerdict, stage: &str, step: u32, steps: u32) -> f64 {
    let total = v.total_s.max(1e-9);
    let within = if steps == 0 { 0.0 } else { (step as f64 / steps as f64).clamp(0.0, 1.0) };
    let done = match stage {
        "text" => v.text_s * within,
        "dit" => v.text_s + v.dit_s * within,
        "vae" => v.text_s + v.dit_s + v.vae_s * within,
        "write" => total,
        _ => 0.0,
    };
    (done / total).clamp(0.0, 1.0)
}

/// Time left in milliseconds: the elapsed time scaled by the fraction done (`None` before 2% is done: too early to say).
pub fn eta_ms(elapsed_ms: u64, fraction: f64) -> Option<u64> {
    if !fraction.is_finite() || fraction < 0.02 {
        return None;
    }
    if fraction >= 1.0 {
        return Some(0);
    }
    let left = if plant(3) { elapsed_ms as f64 * fraction / (1.0 - fraction) } else { elapsed_ms as f64 * (1.0 - fraction) / fraction };
    Some(left.round() as u64)
}

/// The words of the time verdict, as a coded message the page translates (`err_vid_time_<class>`, arguments: the duration at the fast
/// measured run and at the slow one; the class is the one of the slow end, the cautious one). The words say it is an estimate.
pub fn time_words(slow_s: f64, fast_s: f64) -> String {
    let class = class_of(slow_s);
    let (f, d) = (fmt_duration(fast_s.min(slow_s)), fmt_duration(slow_s));
    let en = match class {
        "minutes" => "This clip should take between about {f} and about {d} on this computer (an estimate from two measured runs of this model, one on a fast machine and one on an old laptop, scaled to the processors of this computer; it is not a measurement of this computer).",
        "hours" => "This clip should take between about {f} and about {d} on this computer: leave it working and do not plan around it (an estimate from two measured runs of this model, one on a fast machine and one on an old laptop, scaled to the processors of this computer; it is not a measurement of this computer).",
        "days" => "This clip should take between about {f} and about {d} on this computer: days of work. Choose fewer frames, fewer steps or the smallest size that still gives a picture (an estimate from two measured runs of this model, not a measurement of this computer).",
        _ => "This clip would take between about {f} and about {d} on this computer: not realistic. Choose far fewer frames and fewer steps, or use a bigger machine (an estimate from two measured runs of this model, not a measurement of this computer).",
    };
    let code = format!("err_vid_time_{class}");
    crate::errcode::coded_owned(&code, vec![f.clone(), d.clone()], en.replace("{f}", &f).replace("{d}", &d))
}

/// The memory the clip needs in MiB: the largest of the three parts (they are never resident together) plus the activations of the DiT
/// and the VAE working set, plus a fixed overhead. An estimate (activations about 2 bytes per element, a few live tensors).
pub fn memory_need_mb(e: &VidEntry, width: u32, height: u32, frames: u32) -> u64 {
    let n = work(e, width, height, frames, 1, false).tokens as f64;
    let (d, f) = (e.arch.dim as f64, e.arch.ffn as f64);
    let act_mb = n * (d * 2.0 * 6.0 + f * 2.0) / (1024.0 * 1024.0);
    let latent_mb = (e.arch.z as f64 * n * 4.0 * (e.arch.token_stride as f64 / e.arch.vae_stride.max(1) as f64).powi(2) * 4.0) / (1024.0 * 1024.0);
    let vae_work_mb = 300.0 + (width as f64 * height as f64 * 3.0 * 4.0 * 64.0) / (1024.0 * 1024.0) / 16.0;
    let parts = (e.arch.text_mb as f64 + 300.0).max(e.arch.dit_mb as f64 + act_mb + latent_mb).max(e.arch.vae_mb as f64 + vae_work_mb);
    (parts + 800.0).ceil() as u64
}

/// The JSON of the time verdict for a size and frame count (the catalog route calls it for the default clip; the page asks again for
/// others through the estimate route). `total_s` (and the parts, the class and the progress of a job) are the SLOW end of the range, the
/// cautious one; `fast_total_s` is the other end; `words` says both. `gflops_source` is `calibrated` or `given`; `lower_bound` is
/// false since a76 (the number is no longer a floor from an assumed speed).
pub fn time_json(e: &VidEntry, size: &str, frames: u32, steps: u32, guidance: f32) -> Value {
    let Some((w, h)) = parse_size(size) else { return Value::Null };
    let wk = work(e, w, h, frames, steps, super::pipeline::uses_guidance(guidance));
    let (slow, fast, source) = machine_speeds();
    let (v, vf) = (time_verdict(&wk, &slow), time_verdict(&wk, &fast));
    json!({
        "size": size, "frames": frames, "steps": steps, "tokens": wk.tokens,
        "text_s": v.text_s.round() as u64, "dit_s": v.dit_s.round() as u64, "vae_s": v.vae_s.round() as u64, "total_s": v.total_s.round() as u64,
        "fast_total_s": vf.total_s.min(v.total_s).round() as u64,
        "class": class_of(v.total_s), "gflops": slow.dit_gflops.round() as u64, "gflops_source": source, "lower_bound": false, "calibrated": source == "calibrated",
        "words": time_words(v.total_s, vf.total_s),
        "seconds_of_video": frames as f64 / e.fps.max(1) as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::videogen::catalog;

    fn wan() -> &'static VidEntry {
        catalog::find("wan2.2-ti2v-5b").unwrap()
    }

    /// The numbers of the study (section 4): 480x256x9, 30 steps with guidance is 6.3 TFLOP per step in the DiT and about 32 minutes at
    /// 100 GFLOP/s; 640x352x17 is 20 TFLOP per step; 1280x704x121 is about 511 TFLOP per forward.
    #[test]
    fn the_flop_counts_match_the_study_tables() {
        let n = work(wan(), 480, 256, 9, 1, false).tokens;
        assert_eq!(n, 360);
        let f = forward_flop(wan(), 360);
        assert!((f - 3.2e12).abs() / 3.2e12 < 0.02, "{f}");
        let w = work(wan(), 640, 352, 17, 1, true);
        assert_eq!(w.tokens, 1100);
        assert!((w.dit - 20.0e12).abs() / 20.0e12 < 0.03, "{}", w.dit);
        assert_eq!(work(wan(), 1280, 704, 121, 1, false).tokens, 27_280);
        let big = forward_flop(wan(), 27_280);
        assert!((big - 511.0e12).abs() / 511.0e12 < 0.01, "{big}");
    }

    fn flat(g: f64) -> Speed {
        Speed { dit_gflops: g, vae_gflops: g }
    }

    #[test]
    fn the_time_for_the_tiny_clip_is_about_half_an_hour_at_a_hundred_gflops() {
        let w = work(wan(), 480, 256, 9, 30, true);
        let v = time_verdict(&w, &flat(100.0));
        assert!((v.dit_s - 1900.0).abs() < 120.0, "dit {}", v.dit_s);
        assert!(v.vae_s > 100.0 && v.vae_s < 250.0, "vae {}", v.vae_s);
        assert!(v.total_s > 1800.0 && v.total_s < 2500.0, "{}", v.total_s);
        assert_eq!(class_of(v.total_s), "minutes");
    }

    /// The constants of the calibration are the arithmetic of `work` on the catalog entry at the measured condition.
    #[test]
    fn a76_the_reference_work_is_the_default_clip_of_the_catalog() {
        let e = wan();
        assert_eq!((e.default_size, e.frames_default, e.steps_default, e.guidance), ("480x256", 9, 30, 5.0), "the measured condition is the product default");
        let one = work(e, 480, 256, 9, 1, true);
        assert_eq!(one.tokens, 360);
        assert!((one.dit - REF_STEP_FLOP).abs() / REF_STEP_FLOP < 1e-5, "{} against {REF_STEP_FLOP}", one.dit);
        assert!((one.vae - REF_VAE_FLOP).abs() / REF_VAE_FLOP < 1e-6, "{} against {REF_VAE_FLOP}", one.vae);
    }

    /// The point of a76: the default clip on a computer like the development laptop (4 logical processors) is predicted at about 75
    /// minutes (measured 4488 s, one run), and on the fast machine at about 23 minutes (measured 1376 s, one run). Each part is within
    /// 5% of its measured seconds. Fails with `BURITI_PLANT_A76_VIDTIME=1` (the old assumption says 17 minutes), `=3` (swapped) and
    /// `=4` (the decoder at the speed of the transformer: 372 s against the measured 323 s).
    #[test]
    fn a76_the_default_clip_is_predicted_at_the_two_measured_times() {
        let w = work(wan(), 480, 256, 9, 30, true);
        let (slow, fast) = speeds_for(4.0, None);
        let (s, f) = (time_verdict(&w, &slow), time_verdict(&w, &fast));
        assert!((s.dit_s - 30.0 * MEASURED_SLOW.step_s).abs() < 0.05 * 30.0 * MEASURED_SLOW.step_s, "transformer {} s against {} measured", s.dit_s, 30.0 * MEASURED_SLOW.step_s);
        assert!((s.vae_s - MEASURED_SLOW.vae_s).abs() < 0.05 * MEASURED_SLOW.vae_s, "decoder {} s against {} measured", s.vae_s, MEASURED_SLOW.vae_s);
        assert!((s.total_s - MEASURED_SLOW.total_s).abs() < 0.05 * MEASURED_SLOW.total_s, "whole clip {} s against {} measured", s.total_s, MEASURED_SLOW.total_s);
        assert!(s.total_s > 70.0 * 60.0 && s.total_s < 80.0 * 60.0, "roughly 75 minutes on the laptop, not a fraction of it: {} s", s.total_s);
        assert!((f.dit_s - 30.0 * MEASURED_FAST.step_s).abs() < 0.05 * 30.0 * MEASURED_FAST.step_s, "{}", f.dit_s);
        assert!((f.vae_s - MEASURED_FAST.vae_s).abs() < 0.05 * MEASURED_FAST.vae_s, "{}", f.vae_s);
        assert!((f.total_s - MEASURED_FAST.total_s).abs() < 0.05 * MEASURED_FAST.total_s, "whole clip {} s against {} measured", f.total_s, MEASURED_FAST.total_s);
        assert_eq!(class_of(s.total_s), "hours", "75 minutes is not a matter of minutes");
        // the assumption it replaces: 50 GFLOP/s per processor promised the same clip in under 20 minutes on the laptop
        let old = time_verdict(&w, &flat(ASSUMED_GFLOPS_PER_CORE * 4.0));
        assert!(old.total_s < 0.3 * MEASURED_SLOW.total_s, "{}", old.total_s);
    }

    /// Fails with `=2` (the speed ignores the processors of the computer). The straight line is an assumption, said so in the code.
    #[test]
    fn a76_the_speed_is_scaled_to_the_processors_and_a_given_speed_replaces_both_ends() {
        let w = work(wan(), 480, 256, 9, 30, true);
        let at = |threads: f64| time_verdict(&w, &speeds_for(threads, None).0).total_s;
        assert!((at(2.0) / at(4.0) - 2.0).abs() < 1e-9, "half the processors, twice the time");
        assert!((at(8.0) / at(4.0) - 0.5).abs() < 1e-9);
        assert!((at(0.0) / at(1.0) - 1.0).abs() < 1e-9, "never less than one processor");
        let (slow, fast) = speeds_for(16.0, None);
        assert!(fast.dit_gflops > slow.dit_gflops && fast.vae_gflops > slow.vae_gflops);
        let (a, b) = speeds_for(4.0, Some(100.0));
        assert_eq!(a, b);
        assert_eq!(a.dit_gflops, 100.0);
        assert!(a.vae_gflops > 100.0 && a.vae_gflops < 130.0, "the decoder keeps the ratio of the slow run: {}", a.vae_gflops);
    }

    #[test]
    fn a_720p_clip_takes_days_and_the_classes_have_their_limits() {
        // study: 30 steps of 1280x704x121 with guidance = 30.7 PFLOP, about 85 hours at 100 GFLOP/s (plus the decode)
        let w = work(wan(), 1280, 704, 121, 30, true);
        let v = time_verdict(&w, &flat(100.0));
        assert_eq!(class_of(v.total_s), "days", "{} s", v.total_s);
        assert!(v.total_s > 80.0 * 3600.0, "{} s", v.total_s);
        assert_eq!(class_of(10.0), "minutes");
        assert_eq!(class_of(3599.0), "minutes");
        assert_eq!(class_of(3600.0), "hours");
        assert_eq!(class_of(86_399.0), "hours");
        assert_eq!(class_of(86_400.0), "days");
        assert_eq!(class_of(14.0 * 86_400.0), "days");
        assert_eq!(class_of(14.0 * 86_400.0 + 1.0), "hopeless");
    }

    #[test]
    fn durations_are_written_in_plain_words() {
        assert_eq!(fmt_duration(1.0), "1 second");
        assert_eq!(fmt_duration(45.0), "45 seconds");
        assert_eq!(fmt_duration(600.0), "10 minutes");
        assert_eq!(fmt_duration(2100.0), "35 minutes");
        assert_eq!(fmt_duration(3.0 * 3600.0), "3 hours");
        assert_eq!(fmt_duration(3.5 * 3600.0), "3.5 hours");
        assert_eq!(fmt_duration(1.0 * 3600.0 + 1.0), "1 hour");
        assert_eq!(fmt_duration(20.0 * 3600.0), "20 hours");
        assert_eq!(fmt_duration(3.0 * 86_400.0), "3 days");
    }

    #[test]
    fn the_words_are_a_coded_message_with_both_ends_of_the_range_and_say_it_is_an_estimate() {
        let s = time_words(2100.0, 600.0);
        assert_eq!(crate::errcode::code_of(&s).as_deref(), Some("err_vid_time_minutes"));
        let (_, args, en) = crate::errcode::parse(&s).unwrap();
        assert_eq!(args, vec!["10 minutes".to_string(), "35 minutes".to_string()]);
        assert!(en.contains("between about 10 minutes and about 35 minutes") && en.contains("estimate") && en.contains("not a measurement of this computer"), "{en}");
        assert!(!en.contains("GFLOP") && !en.contains("or more"), "no assumed speed and no lower bound any more: {en}");
        // the class is the one of the slow end; the fast end is never written above the slow one
        assert_eq!(crate::errcode::code_of(&time_words(4456.0, 1374.0)).as_deref(), Some("err_vid_time_hours"));
        assert_eq!(crate::errcode::parse(&time_words(600.0, 900.0)).unwrap().1, vec!["10 minutes".to_string(), "10 minutes".to_string()]);
        for (t, class) in [(3.0 * 86_400.0, "days"), (1e7, "hopeless")] {
            let s = time_words(t, t / 3.0);
            assert_eq!(crate::errcode::code_of(&s), Some(format!("err_vid_time_{class}")));
            assert!(crate::errcode::parse(&s).unwrap().2.contains("estimate"), "{s}");
        }
    }

    #[test]
    fn progress_fraction_and_eta() {
        let v = TimeVerdict { text_s: 10.0, dit_s: 80.0, vae_s: 10.0, total_s: 100.0 };
        assert!((fraction_done(&v, "text", 1, 1) - 0.10).abs() < 1e-9);
        assert!((fraction_done(&v, "dit", 5, 10) - 0.50).abs() < 1e-9);
        assert!((fraction_done(&v, "vae", 1, 2) - 0.95).abs() < 1e-9);
        assert!((fraction_done(&v, "vae", 2, 2) - 1.0).abs() < 1e-9);
        assert_eq!(eta_ms(10_000, 0.01), None, "too early to say");
        assert_eq!(eta_ms(10_000, 0.5), Some(10_000));
        assert_eq!(eta_ms(30_000, 0.75), Some(10_000));
        assert_eq!(eta_ms(5_000, 1.0), Some(0));
    }

    #[test]
    fn memory_grows_with_the_size_and_the_5b_tiny_clip_fits_in_five_gigabytes() {
        let small = memory_need_mb(wan(), 480, 256, 9);
        let big = memory_need_mb(wan(), 1280, 704, 121);
        assert!(small > 3_500 && small < 5_500, "{small}");
        assert!(big > small + 1_000, "{big} vs {small}");
    }

    /// The machine of the test is whatever it is: only what holds on every machine is asserted.
    #[test]
    fn the_time_json_is_a_range_from_the_measured_runs_and_no_longer_a_lower_bound() {
        let j = time_json(wan(), "480x256", 9, 30, 5.0);
        assert_eq!(j["lower_bound"], false);
        assert!(j["gflops_source"] == "calibrated" || j["gflops_source"] == "given");
        assert_eq!(j["calibrated"], j["gflops_source"] == "calibrated");
        let (slow, fast) = (j["total_s"].as_u64().unwrap(), j["fast_total_s"].as_u64().unwrap());
        assert!(slow > 0 && fast > 0 && fast <= slow, "{j}");
        if j["gflops_source"] == "calibrated" {
            // the measured ratio of the two runs at this condition is 4488 / 1376 = 3.3, whatever the number of processors
            let r = slow as f64 / fast as f64;
            assert!(r > 3.0 && r < 3.5, "{r}");
        }
        assert!(crate::errcode::code_of(j["words"].as_str().unwrap()).unwrap().starts_with("err_vid_time_"));
        assert_eq!(time_json(wan(), "nonsense", 9, 30, 5.0), Value::Null);
    }
}
