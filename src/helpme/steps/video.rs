//! The video step of the battery: ONE tiny clip from each installed video model the user ticked (nothing is ticked by default and
//! nothing is downloaded: the files are several GB). It runs in this process, as Create video does, and a stop is read twice a second
//! and handed to the engine, which ends within a step.
//!
//! The request is fixed: the smallest size of the model, the smallest clip with motion (one latent frame more than the first, 5 frames for
//! Wan), 2 steps, no guidance (one forward per step), seed 42 and a fixed prompt that is never logged or reported. The result is checked
//! for what the engine promised (the frame count, the size, a clip that is not blank), written into the container the page would offer
//! (in memory, never to disk) and that container is read back: every chunk of a WebP, and for an APNG every chunk checksum and every pixel.
//! The pixels of a WebP are NOT decoded (the project has no lossless WebP decoder outside its tests), and the report says so.
//!
//! No golden can be recorded yet (the engine has never run on real weights), so the output comparison reads `video_golden`, whose table is
//! empty data: the step then says "no output comparison". Nothing here touches the settings.

use std::{
    io::Read,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::{clip, extra::not_blank, Ctx};
use crate::{
    helpme::{report::Status, video_golden},
    videogen::{
        self,
        catalog::{self, VidEntry},
        GenRequest, GenResult, Progress,
    },
};

/// The fixed prompt. It is never logged and never written to the report.
pub const PROMPT: &str = "a red ball rolling on green grass";
pub const SEED: u64 = 42;
pub const STEPS: u32 = 2;
/// 1.0 = no guidance: one forward per step and no negative prompt (the clip is a check of the engine, not a good clip).
pub const GUIDANCE: f32 = 1.0;

/// Test-only, `BURITI_PLANT_A37_VIDSTEP=<n>`: 1 = the frame count is not checked, 2 = the size is not checked, 3 = a model that does not
/// fit is accepted by the start route, 4 = a blank clip passes, 5 = a stop is not handed to the engine, 6 = the container is not read,
/// 7 = the prompt is written to the log, 8 = a clip with a broken container is accepted (the checksums are not read), 9 = a model that is
/// not installed is accepted by the start route, 10 = the plan lists a model that does not fit, 11 = the step runs a model that does not
/// fit, 12 = the frame rate is not checked, 13 = the clip is not the smallest size of the model. Never true outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A37_VIDSTEP").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// The tiny request of a model: its size text and the numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Tiny {
    pub size: String,
    pub params: video_golden::Params,
}

pub fn tiny_request(e: &VidEntry) -> Option<Tiny> {
    let mut sizes: Vec<(u32, u32, &str)> = e.sizes.iter().filter_map(|s| catalog::parse_size(s).map(|(w, h)| (w, h, *s))).collect();
    if plant(13) {
        sizes.reverse();
    } else {
        sizes.sort_by_key(|(w, h, _)| u64::from(*w) * u64::from(*h));
    }
    let (w, h, text) = *sizes.first()?;
    let n = e.arch.frames_per_latent.max(1);
    let frames = videogen::snap_frames(n + 1, n, e.frames_max);
    let steps = STEPS.min(e.steps_max.max(1));
    Some(Tiny { size: text.to_string(), params: video_golden::Params { width: w, height: h, frames, steps, seed: SEED, guidance: GUIDANCE } })
}

fn fit_word(v: &str) -> &'static str {
    match v {
        "no_fit" => "nofit",
        "fits" => "fits",
        "tight" => "tight",
        _ => "unknown",
    }
}

/// The video models of the plan: the installed ones whose tiny clip fits the memory of this computer (and, apart, the ones that do not,
/// with the reason, so the page can say why they are not offered).
pub fn plan_rows(port: u16, models: &Path) -> (Vec<Value>, Vec<Value>) {
    let (mut shown, mut hidden) = (vec![], vec![]);
    for e in catalog::all().into_iter().filter(|e| catalog::is_installed(models, e)) {
        let Some(t) = tiny_request(e) else { continue };
        let p = &t.params;
        let fit = videogen::api::fit_json(e, port, &t.size, p.frames);
        let v = fit["verdict"].as_str().unwrap_or("unknown");
        let time = videogen::verdict::time_json(e, &t.size, p.frames, p.steps, p.guidance);
        let secs = time["total_s"].as_u64().unwrap_or(0);
        let row = json!({
            "id": e.id, "name": e.name, "size_mb": e.total_size() / 1_048_576, "fits": fit_word(v), "size": t.size, "frames": p.frames, "steps": p.steps,
            "est_minutes": secs.div_ceil(60).max(1), "time_words": time["words"], "has_golden": video_golden::find(e, p).is_some(), "experimental": e.experimental,
        });
        if v == "no_fit" && !plant(10) {
            hidden.push(json!({ "id": e.id, "name": e.name, "reason": crate::errcode::english(fit["reason"].as_str().unwrap_or("")) }));
        } else {
            shown.push(row);
        }
    }
    (shown, hidden)
}

/// A refusal of the start route: the error code, its arguments and the English text.
pub type Refusal = (&'static str, Vec<String>, String);

/// The ids a start request may carry: an installed model of the catalog whose tiny clip fits the memory; anything else is refused with the reason.
pub fn validate_ids(port: u16, models: &Path, ids: &[String]) -> Result<Vec<String>, Refusal> {
    let mut out: Vec<String> = vec![];
    for id in ids.iter().take(8) {
        let unknown = || ("err_hm_bad_model", vec![clip(id, 60)], format!("Unknown model: {}.", clip(id, 60)));
        let Some(e) = catalog::find(id).filter(|e| plant(9) || catalog::is_installed(models, e)) else { return Err(unknown()) };
        let t = tiny_request(e).ok_or_else(unknown)?;
        let fit = videogen::api::fit_json(e, port, &t.size, t.params.frames);
        if fit["verdict"] == "no_fit" && !plant(3) {
            let why = crate::errcode::english(fit["reason"].as_str().unwrap_or(""));
            return Err(("err_hm_vid_nofit", vec![e.name.to_string(), why.clone()], format!("{} does not fit the memory of this computer: {}", e.name, why)));
        }
        if !out.iter().any(|x| x == e.id) {
            out.push(e.id.to_string());
        }
    }
    Ok(out)
}

/// What the engine promised, read from its result: `(status, item name, detail)`.
pub fn check_clip(r: &GenResult, p: &video_golden::Params, fps: u32) -> Vec<(Status, &'static str, String)> {
    let mut v = vec![];
    if !plant(1) {
        let (s, d) = if r.frames.len() == p.frames as usize {
            (Status::Pass, format!("{} frames, as asked", r.frames.len()))
        } else {
            (Status::Fail, format!("{} frames came back, {} were asked", r.frames.len(), p.frames))
        };
        v.push((s, "frame count", d));
    }
    if !plant(2) {
        let want = p.width as usize * p.height as usize * 3;
        let ok = r.width == p.width && r.height == p.height && r.frames.iter().all(|f| f.len() == want);
        let (s, d) = if ok { (Status::Pass, format!("{}x{}, every frame {want} bytes", p.width, p.height)) } else { (Status::Fail, format!("the clip is {}x{}, {}x{} was asked, or a frame has the wrong number of bytes", r.width, r.height, p.width, p.height)) };
        v.push((s, "frame size", d));
    }
    if !plant(12) {
        let (s, d) = if r.fps == fps { (Status::Pass, format!("{} frames per second", r.fps)) } else { (Status::Fail, format!("{} frames per second came back, the model says {fps}", r.fps)) };
        v.push((s, "frame rate", d));
    }
    let live = plant(4) || r.frames.iter().any(|f| not_blank(f));
    v.push(if live { (Status::Pass, "not blank", "at least one frame is not one flat colour (the content is not judged)".to_string()) } else { (Status::Finding, "not blank", "every frame is blank (one flat colour) or empty".to_string()) });
    v
}

// ------------------------------------------------------------------------------------------------ reading the container back

fn le24(b: &[u8]) -> u32 {
    b[0] as u32 | (b[1] as u32) << 8 | (b[2] as u32) << 16
}
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// The chunks of a RIFF body: `(fourcc, payload)`, odd sizes padded to even. Err = a chunk runs past the end.
fn riff_chunks(mut b: &[u8]) -> Result<Vec<([u8; 4], &[u8])>, String> {
    let mut out = vec![];
    while !b.is_empty() {
        if b.len() < 8 {
            return Err("a chunk header is cut short".into());
        }
        let size = le32(&b[4..8]) as usize;
        let end = 8usize.checked_add(size).filter(|e| *e <= b.len()).ok_or("a chunk runs past the end of the file")?;
        out.push(([b[0], b[1], b[2], b[3]], &b[8..end]));
        b = &b[(end + (size & 1)).min(b.len())..];
    }
    Ok(out)
}

fn check_webp(bytes: &[u8], w: u32, h: u32, n: u32) -> Result<String, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err("not a RIFF/WEBP file".into());
    }
    if le32(&bytes[4..8]) as usize != bytes.len() - 8 {
        return Err("the RIFF size does not match the file size".into());
    }
    let chunks = riff_chunks(&bytes[12..])?;
    let Some((k, vp8x)) = chunks.first() else { return Err("no chunks".into()) };
    if k != b"VP8X" || vp8x.len() != 10 {
        return Err("the first chunk is not a VP8X header".into());
    }
    if vp8x[0] & 0x02 == 0 {
        return Err("the animation flag is not set".into());
    }
    if le24(&vp8x[4..7]) + 1 != w || le24(&vp8x[7..10]) + 1 != h {
        return Err("the canvas size is not the size of the clip".into());
    }
    if !chunks.iter().any(|(k, d)| k == b"ANIM" && d.len() == 6) {
        return Err("no ANIM chunk".into());
    }
    let frames: Vec<&&[u8]> = chunks.iter().filter(|(k, _)| k == b"ANMF").map(|(_, d)| d).collect();
    if frames.len() != n as usize {
        return Err(format!("{} frames in the file, {n} expected", frames.len()));
    }
    for (i, f) in frames.iter().enumerate() {
        if f.len() < 24 {
            return Err(format!("frame {i} is too short"));
        }
        if le24(&f[6..9]) + 1 != w || le24(&f[9..12]) + 1 != h {
            return Err(format!("frame {i} has another size than the canvas"));
        }
        let inner = riff_chunks(&f[16..])?;
        let Some((k, v)) = inner.first() else { return Err(format!("frame {i} has no image data")) };
        if k != b"VP8L" || v.len() < 5 || v[0] != 0x2f {
            return Err(format!("frame {i} is not a lossless image"));
        }
        let (vw, vh) = (1 + (v[1] as u32 | ((v[2] as u32 & 0x3f) << 8)), 1 + ((v[2] as u32 >> 6) | ((v[3] as u32) << 2) | ((v[4] as u32 & 0x0f) << 10)));
        if vw != w || vh != h {
            return Err(format!("the image of frame {i} says {vw}x{vh}"));
        }
    }
    Ok(format!("animated lossless WebP, {n} frames of {w}x{h}, {} bytes; every chunk and every frame header read (the pixels were not decoded)", bytes.len()))
}

fn check_apng(bytes: &[u8], frames: &[Vec<u8>], w: u32, h: u32) -> Result<String, String> {
    const SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if bytes.len() < 8 || bytes[..8] != SIG {
        return Err("not a PNG file".into());
    }
    let mut at = 8usize;
    let mut chunks: Vec<([u8; 4], &[u8])> = vec![];
    while at < bytes.len() {
        if bytes.len() - at < 12 {
            return Err("a chunk is cut short".into());
        }
        let len = be32(&bytes[at..]) as usize;
        let end = (at + 8).checked_add(len).and_then(|e| e.checked_add(4)).filter(|e| *e <= bytes.len()).ok_or("a chunk runs past the end of the file")?;
        let (kind, data, crc) = (&bytes[at + 4..at + 8], &bytes[at + 8..end - 4], be32(&bytes[end - 4..end]));
        if !plant(8) && crate::video_out::crc32(&bytes[at + 4..end - 4]) != crc {
            return Err(format!("the checksum of a {} chunk is wrong", String::from_utf8_lossy(kind)));
        }
        chunks.push(([kind[0], kind[1], kind[2], kind[3]], data));
        at = end;
    }
    let ihdr = chunks.first().filter(|(k, d)| k == b"IHDR" && d.len() == 13).map(|(_, d)| *d).ok_or("no IHDR header")?;
    if be32(ihdr) != w || be32(&ihdr[4..]) != h || ihdr[8] != 8 || ihdr[9] != 2 {
        return Err("the header is not an 8-bit RGB picture of the size of the clip".into());
    }
    let actl = chunks.iter().find(|(k, _)| k == b"acTL").map(|(_, d)| *d).filter(|d| d.len() == 8).ok_or("no acTL chunk")?;
    if be32(actl) as usize != frames.len() {
        return Err(format!("acTL says {} frames, {} expected", be32(actl), frames.len()));
    }
    // the compressed data of each frame: after its fcTL, IDAT (the first frame) or fdAT (the others, 4 bytes of sequence first)
    let mut data: Vec<Vec<u8>> = vec![];
    for (k, d) in &chunks {
        match k {
            b"fcTL" => {
                if d.len() != 26 || be32(&d[4..]) != w || be32(&d[8..]) != h {
                    return Err("a frame control chunk is not the size of the clip".into());
                }
                data.push(vec![]);
            }
            b"IDAT" => data.last_mut().ok_or("image data before the first frame control chunk")?.extend_from_slice(d),
            b"fdAT" if d.len() >= 4 => data.last_mut().ok_or("frame data before the first frame control chunk")?.extend_from_slice(&d[4..]),
            _ => {}
        }
    }
    if data.len() != frames.len() {
        return Err(format!("{} frames in the file, {} expected", data.len(), frames.len()));
    }
    let stride = w as usize * 3;
    for (i, (z, want)) in data.iter().zip(frames).enumerate() {
        let mut raw = vec![];
        let limit = ((stride + 1) * h as usize + 1) as u64;
        flate2::read::ZlibDecoder::new(z.as_slice()).take(limit).read_to_end(&mut raw).map_err(|e| format!("frame {i} does not inflate: {e}"))?;
        if raw.len() != (stride + 1) * h as usize {
            return Err(format!("frame {i} inflates to {} bytes, {} expected", raw.len(), (stride + 1) * h as usize));
        }
        for (y, row) in raw.chunks_exact(stride + 1).enumerate() {
            let line = &want[y * stride..(y + 1) * stride];
            let mut prev = [0u8; 3];
            for x in 0..stride {
                let left = if x >= 3 { prev[x % 3] } else { 0 };
                let v = match row[0] {
                    0 => row[1 + x],
                    1 => row[1 + x].wrapping_add(left),
                    f => return Err(format!("frame {i} uses the filter {f}, which this check does not read")),
                };
                if v != line[x] {
                    return Err(format!("the pixels of frame {i} differ from the frame the engine made (row {y})"));
                }
                prev[x % 3] = v;
            }
        }
    }
    Ok(format!("animated PNG, {} frames of {w}x{h}, {} bytes; every checksum read and every pixel decoded and identical to the engine's frame", frames.len(), bytes.len()))
}

/// Reads the written clip back. `frames` are the frames the engine made (an APNG is lossless, so its pixels must equal them).
pub fn check_container(bytes: &[u8], mime: &str, frames: &[Vec<u8>], w: u32, h: u32) -> Result<String, String> {
    if plant(6) {
        return Ok("not read".into());
    }
    match mime {
        "image/webp" => check_webp(bytes, w, h, frames.len() as u32),
        "image/apng" => check_apng(bytes, frames, w, h),
        #[cfg(test)]
        "application/x-buriti-frames" => {
            // the stand-in container of the tests: BVFR, width, height, fps, count, then the raw frames
            if bytes.len() < 20 || &bytes[..4] != b"BVFR" {
                return Err("not the stand-in container".into());
            }
            let u = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            if u(4) != w || u(8) != h || u(16) as usize != frames.len() || bytes.len() != 20 + frames.iter().map(|f| f.len()).sum::<usize>() {
                return Err("the stand-in container does not match the clip".into());
            }
            Ok(format!("stand-in container, {} frames of {w}x{h}", frames.len()))
        }
        other => Err(format!("the container {other} is not one this check can read")),
    }
}

// ------------------------------------------------------------------------------------------------ the step

pub async fn run(ctx: &Ctx) {
    let j = &ctx.job;
    for id in &j.opts.videos {
        if j.stopped() {
            return;
        }
        let Some(e) = catalog::find(id) else { continue };
        let g = Some(e.name);
        j.step("video", &format!("Video generation: one tiny clip with {}", e.name));
        let skip = |why: &str| {
            j.item("video", Status::Skipped, "one clip", why, g);
            j.model_state(e.name, "skipped", "");
            j.tick();
        };
        let Some(t) = tiny_request(e) else {
            skip("the model lists no usable size");
            continue;
        };
        let p = t.params.clone();
        let fit = videogen::api::fit_json(e, ctx.st.port, &t.size, p.frames);
        if fit["verdict"] == "no_fit" && !plant(11) {
            skip(&format!("not enough free memory: {}", crate::errcode::english(fit["reason"].as_str().unwrap_or(""))));
            continue;
        }
        let Some(backend) = videogen::backend_for(ctx.st.port) else {
            skip("the video engine is not available");
            continue;
        };
        let dir = catalog::folder_of(&ctx.st.paths.models, e.id);
        let time = videogen::verdict::time_json(e, &t.size, p.frames, p.steps, p.guidance);
        j.model_state(e.name, "testing", "");
        j.log(&format!(
            "{}: {}, {} frames at {} per second, {} steps, seed {}, no guidance; the prompt is fixed and is not recorded; estimated time at least {} ({} speed of this computer)",
            e.name, t.size, p.frames, e.fps, p.steps, p.seed, time["words"].as_str().unwrap_or("unknown"), time["gflops_source"].as_str().unwrap_or("assumed")
        ));
        if plant(7) {
            j.log(&format!("prompt: {PROMPT}"));
        }
        let req = GenRequest { prompt: PROMPT.to_string(), negative_prompt: None, width: p.width, height: p.height, frames: p.frames, steps: p.steps, seed: p.seed, guidance: p.guidance, shift: e.shift, fps: e.fps, first_frame: None, sampler: Default::default() };
        let cancel = Arc::new(AtomicBool::new(false));
        let (c2, job) = (cancel.clone(), j.clone());
        let rss0 = ctx.rss_mb().await;
        let mut peak = rss0;
        let t0 = Instant::now();
        let mut handle = tokio::task::spawn_blocking(move || {
            let on = |pr: Progress| {
                if pr.step == 0 || pr.step == pr.steps {
                    job.log(&format!("{}: {} of {}", pr.stage, pr.step, pr.steps));
                }
            };
            backend.generate(&dir, &req, &c2, &on)
        });
        let mut ticks = 0u32;
        let joined = loop {
            tokio::select! {
                r = &mut handle => break Some(r),
                _ = tokio::time::sleep(Duration::from_millis(500)) => {
                    ticks += 1;
                    if ticks % 4 == 0 {
                        peak = peak.max(ctx.rss_mb().await);
                    }
                    if j.stopped() {
                        if !plant(5) {
                            cancel.store(true, Ordering::SeqCst);
                        }
                        break None;
                    }
                }
            }
        };
        let Some(joined) = joined else {
            // the engine really ends before the job does: one heavy thing at a time, and nothing is left in memory
            let _ = handle.await;
            j.model_state(e.name, "stopped", "");
            return;
        };
        let secs = t0.elapsed().as_secs_f64();
        peak = peak.max(ctx.rss_mb().await);
        let res = joined.unwrap_or_else(|_| Err("the video engine stopped unexpectedly".to_string()));
        match res {
            Err(err) if err == "cancelled" || super::is_stop(&err) => {
                j.model_state(e.name, "stopped", "");
                return;
            }
            Err(err) => {
                j.item("video", Status::Fail, "one clip", &clip(&crate::errcode::english(&err), 240), g);
                j.model_state(e.name, "failed", "");
            }
            Ok(r) => {
                for (s, name, d) in check_clip(&r, &p, e.fps) {
                    j.item("video", s, name, &d, g);
                }
                let (cs, cd) = match videogen::out_for(ctx.st.port).write(&r.frames, r.width, r.height, r.fps, e.format) {
                    Ok((bytes, mime)) => match check_container(&bytes, mime, &r.frames, r.width, r.height) {
                        Ok(d) => (Status::Pass, format!("{mime}: {d}")),
                        Err(why) => (Status::Fail, format!("{mime}: {why}")),
                    },
                    Err(why) => (Status::Fail, format!("the clip could not be written: {}", clip(&crate::errcode::english(&why), 200))),
                };
                j.item("video", cs, "container", &cd, g);
                let fp = video_golden::fingerprint(&r.frames);
                j.line("video", &format!("{}: fingerprint {fp} (SHA-256 of every pixel, first 16 hex characters; to record a golden, add it to tools/fixtures/models/video-goldens.json)", e.name));
                match video_golden::compare(video_golden::find(e, &p), &fp) {
                    video_golden::Verdict::NoComparison => j.item("video", Status::Skipped, "output comparison", "no output comparison: no golden is recorded for this model and request (the video engine has never run on real weights; not a failure)", g),
                    video_golden::Verdict::Same => j.item("video", Status::Pass, "output comparison", &format!("the same pixels as the recorded golden (fingerprint {fp})"), g),
                    video_golden::Verdict::Differs { expected } => j.item("video", Status::Finding, "output comparison", &format!("the pixels differ from the recorded golden (fingerprint {fp}, recorded {expected}); float summation order can differ between processors"), g),
                }
                j.line("video", &format!("{}: {secs:.0} s on this machine (estimate: at least {}); memory of the program before: {rss0} MB, highest seen: {peak} MB (sampled every 2 s, so the true peak can be higher); the clip was held in memory only and nothing was written to disk", e.name, time["words"].as_str().unwrap_or("unknown")));
                j.model_state(e.name, "done", "");
            }
        }
        j.tick();
    }
}
