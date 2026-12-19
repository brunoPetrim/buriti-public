//! The two honest verdicts the page shows BEFORE a clip starts: how long it will take (arithmetic from the model's FLOPs over a processor
//! speed, in words) and whether it fits in memory. Both are ESTIMATES made from the model's published sizes (the Wan 2.2 study, section 4);
//! none of it is measured. The time is a LOWER bound: attention, normalisation and the VAE run in float and are slower than the integer
//! matrix products the speed assumes.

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

/// What one core is assumed to sustain on the model's matrix products (int8 kernels), in GFLOP/s. The study measured about 100 GFLOP/s
/// for the 2-core development laptop at best, so 50 per core. An ASSUMPTION until the link/speed test measures the machine.
pub const ASSUMED_GFLOPS_PER_CORE: f64 = 50.0;
/// The prompt length assumed for the text encoder (tokens), per prompt.
pub const ASSUMED_PROMPT_TOKENS: f64 = 60.0;

/// The processor speed used by the verdict and where it comes from: `BURITI_CPU_GFLOPS` (diagnostic, a measured number typed by the
/// owner) or the assumption per core times the cores this process may use.
pub fn cpu_gflops() -> (f64, &'static str) {
    if let Some(g) = std::env::var("BURITI_CPU_GFLOPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|g| g.is_finite() && *g > 0.0) {
        return (g, "given");
    }
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2) as f64;
    (ASSUMED_GFLOPS_PER_CORE * cores, "assumed")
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

/// How long a clip takes, in seconds per part, at `gflops` GFLOP/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeVerdict {
    pub text_s: f64,
    pub dit_s: f64,
    pub vae_s: f64,
    pub total_s: f64,
}

pub fn time_verdict(w: &Work, gflops: f64) -> TimeVerdict {
    let g = (gflops * 1e9).max(1.0);
    let (text_s, dit_s, vae_s) = (w.text / g, w.dit / g, w.vae / g);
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

/// The words of the time verdict, as a coded message the page translates (`err_vid_time_<class>`, arguments: duration, GFLOP/s).
pub fn time_words(total_s: f64, gflops: f64) -> String {
    let class = class_of(total_s);
    let (d, g) = (fmt_duration(total_s), format!("{}", gflops.round() as u64));
    let en = match class {
        "minutes" => "This clip should take about {d} or more on this computer (arithmetic from the size of the model at {g} GFLOP/s, an estimate and not a measurement; a faster computer takes less).",
        "hours" => "This clip should take about {d} or more on this computer: leave it working and do not plan around it (arithmetic from the size of the model at {g} GFLOP/s, an estimate and not a measurement).",
        "days" => "This clip should take about {d} or more on this computer: days of work. Choose a smaller size, fewer frames or fewer steps (arithmetic at {g} GFLOP/s, an estimate).",
        _ => "This clip would take about {d} on this computer: not realistic. Choose a much smaller size, fewer frames or fewer steps (arithmetic at {g} GFLOP/s, an estimate).",
    };
    let code = format!("err_vid_time_{class}");
    crate::errcode::coded_owned(&code, vec![d.clone(), g.clone()], en.replace("{d}", &d).replace("{g}", &g))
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

/// The JSON of both verdicts for a size and frame count (the catalog route calls it for the default clip; the page asks again for others
/// through the same fields). `time` has the seconds, the class and the coded words; `gflops_source` says whether the speed is an assumption.
pub fn time_json(e: &VidEntry, size: &str, frames: u32, steps: u32, guidance: f32) -> Value {
    let Some((w, h)) = parse_size(size) else { return Value::Null };
    let wk = work(e, w, h, frames, steps, super::pipeline::uses_guidance(guidance));
    let (g, source) = cpu_gflops();
    let v = time_verdict(&wk, g);
    json!({
        "size": size, "frames": frames, "steps": steps, "tokens": wk.tokens,
        "text_s": v.text_s.round() as u64, "dit_s": v.dit_s.round() as u64, "vae_s": v.vae_s.round() as u64, "total_s": v.total_s.round() as u64,
        "class": class_of(v.total_s), "gflops": g.round() as u64, "gflops_source": source, "lower_bound": true, "words": time_words(v.total_s, g),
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

    #[test]
    fn the_time_for_the_tiny_clip_is_about_half_an_hour_at_a_hundred_gflops() {
        let w = work(wan(), 480, 256, 9, 30, true);
        let v = time_verdict(&w, 100.0);
        assert!((v.dit_s - 1900.0).abs() < 120.0, "dit {}", v.dit_s);
        assert!(v.vae_s > 100.0 && v.vae_s < 250.0, "vae {}", v.vae_s);
        assert!(v.total_s > 1800.0 && v.total_s < 2500.0, "{}", v.total_s);
        assert_eq!(class_of(v.total_s), "minutes");
    }

    #[test]
    fn a_720p_clip_takes_days_and_the_classes_have_their_limits() {
        // study: 30 steps of 1280x704x121 with guidance = 30.7 PFLOP, about 85 hours at 100 GFLOP/s (plus the decode)
        let w = work(wan(), 1280, 704, 121, 30, true);
        let v = time_verdict(&w, 100.0);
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
    fn the_words_are_a_coded_message_with_the_duration_and_the_speed() {
        let s = time_words(2100.0, 100.0);
        assert_eq!(crate::errcode::code_of(&s).as_deref(), Some("err_vid_time_minutes"));
        let (_, args, en) = crate::errcode::parse(&s).unwrap();
        assert_eq!(args, vec!["35 minutes".to_string(), "100".to_string()]);
        assert!(en.contains("35 minutes") && en.contains("100 GFLOP/s") && en.contains("estimate"), "{en}");
        assert_eq!(crate::errcode::code_of(&time_words(1e7, 100.0)).as_deref(), Some("err_vid_time_hopeless"));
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

    #[test]
    fn the_time_json_says_it_is_a_lower_bound_and_an_assumption() {
        let j = time_json(wan(), "480x256", 9, 30, 5.0);
        assert_eq!(j["lower_bound"], true);
        assert!(j["gflops_source"] == "assumed" || j["gflops_source"] == "given");
        assert!(j["total_s"].as_u64().unwrap() > 0);
        assert_eq!(time_json(wan(), "nonsense", 9, 30, 5.0), Value::Null);
    }
}
