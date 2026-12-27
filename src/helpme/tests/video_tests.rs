//! Tests of the video step of the battery (`steps/video.rs`), the golden table of video clips (`video_golden.rs`), and the page contract of
//! the plan. The engine is the fake of `videogen` (frames with a moving bar) or a small stand-in written here; no weights are read.
//! Planted bugs `BURITI_PLANT_A37_VIDSTEP=1..13` (see `steps::video::plant`) and `BURITI_PLANT_A37_VIDGOLD=1..3` (`video_golden::plant`): the
//! tests named below must fail with them.
//!
//! 1 `a_clip_with_the_wrong_numbers_fails`, 2 same, 3 `a_video_start_refuses_what_does_not_fit_or_is_not_installed`,
//! 4 `a_blank_clip_is_a_finding`, 5 `a_stop_ends_a_clip_that_is_being_made`, 6 `the_container_reader_reads_both_files_back`,
//! 7 `a_video_battery_makes_one_tiny_clip_and_checks_it`, 8 `the_container_reader_reads_both_files_back`, 9 as 3,
//! 10 `the_plan_offers_only_the_installed_video_models_that_fit`, 11 `a_model_that_stopped_fitting_is_skipped_by_the_step`,
//! 12 `a_clip_with_the_wrong_numbers_fails`, 13 `the_plan_offers_only_the_installed_video_models_that_fit`.

use std::{
    path::Path,
    sync::{atomic::AtomicBool, Arc, Mutex},
};

use serde_json::{json, Value};

use super::*;
use crate::{
    helpme::{steps::video, video_golden},
    video_out::{Format, Frame},
    videogen::{
        catalog::{self, VidEntry},
        FakeBackend, GenRequest, GenResult, Progress, VideoBackend,
    },
};

// ------------------------------------------------------------------------------------------------ helpers

fn install_video(r: &Rig, e: &VidEntry) {
    let d = catalog::folder_of(&r.st.paths.models, e.id);
    std::fs::create_dir_all(&d).unwrap();
    for f in e.files {
        std::fs::write(d.join(f.name), b"x").unwrap();
    }
}

/// A fake video engine for this server and a RAM that fits the test model.
fn use_backend(r: &Rig, b: Arc<dyn VideoBackend>) {
    crate::videogen::tests::OVERRIDES.lock().unwrap().push((r.port, Some(b)));
    crate::videogen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 64_000, Some(60_000)));
}

/// The fake that remembers every request it was given.
struct Rec {
    inner: FakeBackend,
    seen: Mutex<Vec<GenRequest>>,
}

impl VideoBackend for Rec {
    fn generate(&self, p: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        self.seen.lock().unwrap().push(req.clone());
        self.inner.generate(p, req, cancel, progress)
    }
}

fn rec(step_ms: u64) -> Arc<Rec> {
    Arc::new(Rec { inner: FakeBackend { step_ms }, seen: Mutex::new(vec![]) })
}

fn files_under(root: &Path) -> Vec<String> {
    fn walk(d: &Path, root: &Path, out: &mut Vec<String>) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, root, out);
            } else {
                out.push(p.strip_prefix(root).unwrap().display().to_string());
            }
        }
    }
    let mut v = vec![];
    walk(root, root, &mut v);
    v.sort();
    v
}

fn tiny(e: &VidEntry) -> video::Tiny {
    video::tiny_request(e).expect("a usable size")
}

fn result_of(p: &video_golden::Params, fps: u32, shade: u8) -> GenResult {
    let frames = (0..p.frames).map(|i| (0..p.width * p.height * 3).map(|k| shade.wrapping_add(((k + i * 7) % 251) as u8)).collect()).collect();
    GenResult { frames, width: p.width, height: p.height, fps }
}

fn item_of<'a>(js: &'a Value, name: &str) -> &'a Value {
    find_item(js, "video", name).unwrap_or_else(|| panic!("no item {name:?} in the video section: {}", js["sections"]))
}

// ------------------------------------------------------------------------------------------------ the request and the plan

#[test]
fn the_tiny_request_is_the_smallest_clip_with_motion() {
    let t = tiny(&catalog::TEST_ENTRY);
    assert_eq!((t.size.as_str(), t.params.width, t.params.height), ("64x32", 64, 32), "the smallest size, not the default or the last");
    assert_eq!((t.params.frames, t.params.steps, t.params.seed, t.params.guidance), (5, 2, 42, 1.0));
    let wan = tiny(catalog::find("wan2.2-ti2v-5b").unwrap());
    assert_eq!((wan.size.as_str(), wan.params.frames), ("480x256", 5), "Wan: the first size and 4k+1 frames");
    for e in catalog::all() {
        if let Some(t) = video::tiny_request(e) {
            assert!(catalog::frames_ok(t.params.frames, e.arch.frames_per_latent) && t.params.frames <= e.frames_max, "{}", e.id);
            assert!(t.params.steps >= 1 && t.params.steps <= e.steps_max.max(1), "{}", e.id);
        }
    }
}

/// Fails with `BURITI_PLANT_A37_VIDSTEP=10` (a model that does not fit is listed) and `=13` (not the smallest size).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_plan_offers_only_the_installed_video_models_that_fit() {
    let r = rig().await;
    use_backend(&r, rec(1));
    let p: Value = serde_json::from_str(&r.get("/helpme/plan").await.1).unwrap();
    assert_eq!((p["videos"].clone(), p["videos_nofit"].clone()), (json!([]), json!([])), "nothing installed: nothing offered");
    install_video(&r, &catalog::TEST_ENTRY);
    install_video(&r, &catalog::TEST_HUGE);
    let p: Value = serde_json::from_str(&r.get("/helpme/plan").await.1).unwrap();
    let v = p["videos"].as_array().unwrap();
    assert_eq!(v.len(), 1, "{p}");
    assert_eq!((v[0]["id"].as_str(), v[0]["size"].as_str(), v[0]["frames"].as_u64(), v[0]["steps"].as_u64()), (Some("test-vid"), Some("64x32"), Some(5), Some(2)));
    assert_eq!((v[0]["fits"].as_str(), v[0]["has_golden"].as_bool()), (Some("fits"), Some(false)));
    assert!(v[0]["est_minutes"].as_u64().unwrap() >= 1 && v[0]["time_words"].is_string());
    let no = p["videos_nofit"].as_array().unwrap();
    assert_eq!(no.len(), 1, "{p}");
    assert_eq!(no[0]["id"], "test-vid-huge");
    assert!(no[0]["reason"].as_str().unwrap().contains("Needs about"), "the reason is said in words: {}", no[0]);
}

/// Fails with `BURITI_PLANT_A37_VIDSTEP=3` (a model that does not fit is accepted) and `=9` (a model that is not installed is accepted).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_video_start_refuses_what_does_not_fit_or_is_not_installed() {
    let r = rig().await;
    use_backend(&r, rec(1));
    install_video(&r, &catalog::TEST_HUGE);
    let (s, b) = r.post("/helpme/start", json!({ "videos": ["test-vid-huge"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_vid_nofit"), "{b}");
    let en = b["en"].as_str().unwrap_or_default().to_string();
    assert!(en.contains("Test huge video model") && en.contains("Needs about"), "the refusal says which model and why: {en}");
    // in the catalog but not installed, and not in the catalog at all
    let (s, b) = r.post("/helpme/start", json!({ "videos": ["test-vid-unconfirmed"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    let (s, b) = r.post("/helpme/start", json!({ "videos": ["no-such-video-model"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    assert!(crate::helpme::job::current(r.port).is_none(), "a refused request starts nothing");
}

// ------------------------------------------------------------------------------------------------ the whole step

/// The battery with one video model: ONE tiny clip with the fixed request, every check in the report, nothing kept. Fails with
/// `BURITI_PLANT_A37_VIDSTEP=6` (the container is not read), `=7` (the prompt is logged), `=1`, `=2`, `=12` (a check is missing).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_video_battery_makes_one_tiny_clip_and_checks_it() {
    let r = rig().await;
    install_video(&r, &catalog::TEST_ENTRY);
    let b = rec(5);
    use_backend(&r, b.clone());
    let before_settings = r.settings_json().await;
    let before_files = files_under(&r.dir);
    let (s, body) = r.post("/helpme/start", json!({ "videos": ["test-vid"] })).await;
    assert_eq!(s, 200, "{body}");
    r.wait_state(&["done"], 60).await;
    let seen = b.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "one clip, one request");
    let q = &seen[0];
    assert_eq!((q.width, q.height, q.frames, q.steps, q.seed), (64, 32, 5, 2, 42));
    assert_eq!((q.guidance, q.negative_prompt.clone(), q.first_frame.is_some()), (1.0, None, false), "no guidance, no negative prompt, text to video");
    let js = r.report_json().await;
    for name in ["frame count", "frame size", "frame rate", "not blank", "container"] {
        assert_eq!(item_of(&js, name)["status"], "PASS", "{name}: {}", item_of(&js, name));
    }
    assert!(item_of(&js, "container")["detail"].as_str().unwrap().contains("stand-in container"), "the written clip was read back: {}", item_of(&js, "container"));
    let cmp = item_of(&js, "output comparison");
    assert_eq!(cmp["status"], "SKIPPED");
    assert!(cmp["detail"].as_str().unwrap().contains("no output comparison"), "{cmp}");
    let lines = js["sections"].as_array().unwrap().iter().find(|s| s["id"] == "video").unwrap()["lines"].to_string();
    assert!(lines.contains("fingerprint") && lines.contains("memory of the program before") && lines.contains("nothing was written to disk"), "{lines}");
    // the prompt is in neither the report nor the log; no file is left behind; the settings are as they were
    let txt = r.get("/helpme/report?format=txt").await.1;
    let st = r.status().await.to_string();
    assert!(!txt.contains(video::PROMPT) && !st.contains(video::PROMPT), "the fixed prompt is never recorded");
    let after: Vec<_> = files_under(&r.dir).into_iter().filter(|f| !f.contains("helpme-report.json")).collect(); // the report of the battery itself (a68)
    assert_eq!(after, before_files, "the clip was held in memory and nothing was left on disk");
    assert_eq!(r.settings_json().await, before_settings);
    assert_eq!(r.status().await["models"][0]["state"], "done");
}

/// The same with the real writer: the webp the page would offer is read back. Fails with `BURITI_PLANT_A37_VIDSTEP=6`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_clip_is_written_in_the_real_container_and_read_back() {
    let r = rig().await;
    install_video(&r, &catalog::TEST_ENTRY);
    use_backend(&r, rec(1));
    crate::videogen::tests::OUT_OVERRIDES.lock().unwrap().push((r.port, crate::videogen::real::real_out()));
    let (s, body) = r.post("/helpme/start", json!({ "videos": ["test-vid"] })).await;
    assert_eq!(s, 200, "{body}");
    r.wait_state(&["done"], 60).await;
    let js = r.report_json().await;
    let c = item_of(&js, "container");
    assert_eq!(c["status"], "PASS", "{c}");
    assert!(c["detail"].as_str().unwrap().contains("animated lossless WebP, 5 frames of 64x32"), "{c}");
}

/// A stop ends the clip at once and nothing keeps running. Fails with `BURITI_PLANT_A37_VIDSTEP=5` (the stop is not handed to the engine).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_a_clip_that_is_being_made() {
    let r = rig().await;
    install_video(&r, &catalog::TEST_ENTRY);
    use_backend(&r, rec(8000)); // 8 s a phase: about half a minute unless the stop reaches the engine
    let before = r.settings_json().await;
    let (s, body) = r.post("/helpme/start", json!({ "videos": ["test-vid"] })).await;
    assert_eq!(s, 200, "{body}");
    r.wait_log("text: 0 of 1", 30).await;
    r.post("/helpme/stop", json!({})).await;
    let st = r.wait_state(&["stopped"], 15).await;
    assert_eq!(st["models"][0]["state"], "stopped");
    assert_eq!(r.settings_json().await, before);
}

/// A model that fitted when the plan was read and does not now is skipped with the reason, not run. Fails with `BURITI_PLANT_A37_VIDSTEP=11`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_that_stopped_fitting_is_skipped_by_the_step() {
    let r = rig().await;
    install_video(&r, &catalog::TEST_ENTRY);
    let b = rec(1);
    use_backend(&r, b.clone());
    // the memory is low when the step starts
    crate::videogen::api::RAM_OVERRIDE.lock().unwrap().retain(|(p, _, _)| *p != r.port);
    crate::videogen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 100, Some(50)));
    let job = crate::helpme::job::Job::new(crate::helpme::job::Options { videos: vec!["test-vid".into()], ..Default::default() });
    let ctx = crate::helpme::steps::Ctx { st: r.st.clone(), job: job.clone(), http: r.http.clone(), key: String::new(), private: Private::default(), tmp: r.dir.join("tmp") };
    video::run(&ctx).await;
    let log = job.status_json(&Private::default())["log_tail"].to_string();
    assert!(log.contains("SKIPPED") && log.contains("one clip") && log.contains("not enough free memory"), "{log}");
    assert!(b.seen.lock().unwrap().is_empty(), "the engine was not asked");
}

// ------------------------------------------------------------------------------------------------ what the engine promised

/// Fails with `BURITI_PLANT_A37_VIDSTEP=1` (the frame count), `=2` (the size) and `=12` (the frame rate).
#[test]
fn a_clip_with_the_wrong_numbers_fails() {
    let e = &catalog::TEST_ENTRY;
    let p = tiny(e).params;
    let ok = video::check_clip(&result_of(&p, e.fps, 10), &p, e.fps);
    assert_eq!(ok.iter().map(|c| (c.1, c.0)).collect::<Vec<_>>(), [("frame count", Status::Pass), ("frame size", Status::Pass), ("frame rate", Status::Pass), ("not blank", Status::Pass)]);
    let status_of = |r: &GenResult, name: &str| video::check_clip(r, &p, e.fps).into_iter().find(|c| c.1 == name).map(|c| c.0);
    let mut short = result_of(&p, e.fps, 10);
    short.frames.pop();
    assert_eq!(status_of(&short, "frame count"), Some(Status::Fail));
    let mut wide = result_of(&p, e.fps, 10);
    wide.width += 32;
    assert_eq!(status_of(&wide, "frame size"), Some(Status::Fail));
    let mut thin = result_of(&p, e.fps, 10);
    thin.frames[2].truncate(100);
    assert_eq!(status_of(&thin, "frame size"), Some(Status::Fail), "one frame with the wrong number of bytes");
    let mut slow = result_of(&p, e.fps, 10);
    slow.fps = e.fps + 1;
    assert_eq!(status_of(&slow, "frame rate"), Some(Status::Fail));
}

/// Fails with `BURITI_PLANT_A37_VIDSTEP=4` (a blank clip passes).
#[test]
fn a_blank_clip_is_a_finding() {
    let e = &catalog::TEST_ENTRY;
    let p = tiny(e).params;
    let mut flat = result_of(&p, e.fps, 0);
    for f in &mut flat.frames {
        f.iter_mut().for_each(|b| *b = 77);
    }
    let c = video::check_clip(&flat, &p, e.fps);
    assert_eq!(c.iter().find(|c| c.1 == "not blank").map(|c| c.0), Some(Status::Finding), "every frame one flat colour");
    // one live frame among blank ones is enough: the content is not judged
    flat.frames[3] = result_of(&p, e.fps, 0).frames[3].clone();
    assert_eq!(video::check_clip(&flat, &p, e.fps).iter().find(|c| c.1 == "not blank").map(|c| c.0), Some(Status::Pass));
}

// ------------------------------------------------------------------------------------------------ the container reader

fn frames_of(w: u32, h: u32, n: u32) -> Vec<Frame> {
    (0..n).map(|i| Frame { width: w, height: h, rgb: (0..w * h * 3).map(|k| (k.wrapping_mul(31).wrapping_add(i * 17) % 253) as u8).collect() }).collect()
}

/// Fails with `BURITI_PLANT_A37_VIDSTEP=6` (nothing is read) and `=8` (the APNG checksums are not read).
#[test]
fn the_container_reader_reads_both_files_back() {
    let (w, h, n) = (16u32, 8u32, 5u32);
    let frames = frames_of(w, h, n);
    let raw: Vec<Vec<u8>> = frames.iter().map(|f| f.rgb.clone()).collect();
    let webp = crate::video_out::write(&frames, 24, Format::WebpAnim).unwrap();
    let apng = crate::video_out::write(&frames, 24, Format::Apng).unwrap();
    let d = video::check_container(&webp, "image/webp", &raw, w, h).unwrap();
    assert!(d.contains("animated lossless WebP, 5 frames of 16x8") && d.contains("pixels were not decoded"), "{d}");
    let d = video::check_container(&apng, "image/apng", &raw, w, h).unwrap();
    assert!(d.contains("animated PNG, 5 frames of 16x8") && d.contains("every pixel decoded"), "{d}");
    // a file that is not what the clip says
    assert!(video::check_container(&webp, "image/webp", &raw[..4], w, h).is_err(), "a webp with 5 frames for a clip of 4");
    assert!(video::check_container(&apng, "image/apng", &raw[..4], w, h).is_err(), "an apng with 5 frames for a clip of 4");
    assert!(video::check_container(&webp, "image/webp", &raw, w + 2, h).is_err(), "the canvas is not the size of the clip");
    assert!(video::check_container(&webp, "video/mp4", &raw, w, h).is_err(), "a container this check cannot read is an error, not a pass");
    let mut changed = raw.clone();
    changed[3][5] ^= 0x40;
    assert!(video::check_container(&apng, "image/apng", &changed, w, h).unwrap_err().contains("frame 3"), "lossless: one changed pixel is seen");
    // damage
    let mut bad = webp.clone();
    bad[24] ^= 0x01; // the canvas width of the VP8X header
    assert!(video::check_container(&bad, "image/webp", &raw, w, h).is_err());
    let mut cut = webp.clone();
    cut.truncate(cut.len() - 5);
    assert!(video::check_container(&cut, "image/webp", &raw, w, h).is_err(), "a cut file");
    let mut cut = apng.clone();
    cut.truncate(cut.len() - 5);
    assert!(video::check_container(&cut, "image/apng", &raw, w, h).is_err(), "a cut file");
    let mut bad = apng.clone();
    bad[32] ^= 0x01; // the checksum of the IHDR chunk (8 signature + 8 header of the chunk + 13 data, then 4 of checksum)
    let e = video::check_container(&bad, "image/apng", &raw, w, h).unwrap_err();
    assert!(e.contains("checksum"), "only the checksum is wrong, and it is read: {e}");
    assert!(video::check_container(&[], "image/webp", &raw, w, h).is_err() && video::check_container(&[1, 2, 3], "image/apng", &raw, w, h).is_err());
}

// ------------------------------------------------------------------------------------------------ the golden table

#[test]
fn the_video_golden_table_is_embedded_and_empty_today() {
    let raw = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/fixtures/models/video-goldens.json")).unwrap();
    let t = video_golden::parse(&raw).expect("the embedded table parses");
    assert!(t.is_empty(), "the engine never ran on real weights: nothing can be recorded yet");
    assert!(video_golden::table().is_empty());
    assert!(video_golden::parse("{\"entries\": 3}").is_err() && video_golden::parse("not json").is_err());
    assert!(video_golden::parse("{\"entries\": [{\"id\": \"x\"}]}").is_err(), "an entry with missing fields is an error, not a silent hole");
}

fn table_for(e: &VidEntry, p: &video_golden::Params, fp: &str) -> Vec<video_golden::VGolden> {
    let text = json!({ "format": 1, "entries": [{
        "id": e.id, "dit_sha256": video_golden::dit_sha(e), "width": p.width, "height": p.height, "frames": p.frames, "steps": p.steps,
        "seed": p.seed, "guidance": p.guidance, "fingerprint": fp, "platform": "test",
    }] });
    video_golden::parse(&text.to_string()).unwrap()
}

/// A recorded entry works with no code change: it applies to the same weights and the same request only. Fails with
/// `BURITI_PLANT_A37_VIDGOLD=1` (other weights), `=2` (a mismatch reads as the same) and `=3` (another request).
#[test]
fn a_recorded_video_golden_applies_only_to_the_same_weights_and_request() {
    use video_golden::{compare, find_in, Verdict};
    let e = &catalog::TEST_ENTRY;
    let p = tiny(e).params;
    let t = table_for(e, &p, "0123456789abcdef");
    let g = find_in(&t, e, &p).expect("the same model, file and request");
    assert_eq!(compare(Some(g), "0123456789abcdef"), Verdict::Same);
    assert_eq!(compare(Some(g), "ffffffffffffffff"), Verdict::Differs { expected: "0123456789abcdef".into() });
    assert_eq!(compare(None, "0123456789abcdef"), Verdict::NoComparison);
    // other weights: the same id with another dit.gguf (the second test model has the same id prefix but another file hash)
    let mut other = t.clone();
    other[0].dit_sha256 = "f".repeat(64);
    assert!(find_in(&other, e, &p).is_none(), "a golden of other weights is never compared");
    let mut p2 = p.clone();
    p2.steps += 1;
    assert!(find_in(&t, e, &p2).is_none(), "another number of steps");
    let mut p3 = p.clone();
    p3.seed += 1;
    assert!(find_in(&t, e, &p3).is_none(), "another seed");
    assert!(find_in(&t, &catalog::TEST_HUGE, &p).is_none(), "another model");
}

#[test]
fn the_fingerprint_is_of_every_pixel_in_order() {
    let a = vec![vec![1u8, 2, 3], vec![4, 5, 6]];
    let mut b = a.clone();
    assert_eq!(video_golden::fingerprint(&a), video_golden::fingerprint(&b));
    assert_eq!(video_golden::fingerprint(&a).len(), 16);
    b[1][2] = 7;
    assert_ne!(video_golden::fingerprint(&a), video_golden::fingerprint(&b), "one pixel");
    b = vec![a[1].clone(), a[0].clone()];
    assert_ne!(video_golden::fingerprint(&a), video_golden::fingerprint(&b), "the order of the frames");
}
