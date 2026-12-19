//! Unit tests of the video comparison with a FAKE video engine and a FAKE host (no model, no GPU, no `videogen`). Every rule has a planted
//! bug (`BURITI_PLANT_A23_CMPVID=<n>`, test builds only) that at least one test must catch (the HTTP ones are in `video_http_tests.rs`):
//!   1 both models make a clip at the same moment     -> one_clip_at_a_time_same_seed_and_size
//!   2 model B gets another seed than model A         -> one_clip_at_a_time_same_seed_and_size
//!   3 the cancel flag is not looked at               -> cancel_stops_the_clip_and_the_second_one
//!   4 no time limit on a clip                        -> a_clip_that_hangs_is_stopped_and_the_other_one_is_still_made
//!   5 a clip still inside the engine is not busy     -> an_engine_that_does_not_stop_blocks_the_next_start
//!   6 the blocklist is ignored                       -> http
//!   7 the notice is not enforced                     -> http
//!   8 the same model may be chosen twice             -> the_pick_and_the_plan_are_checked, http
//!   9 the memory verdict is not read                 -> the_memory_verdict_is_read_before_each_clip, http
//!  10 the owner check lets a network request through -> owner_only_refuses_the_network, http
//!  11 the size is not checked against the models     -> the_pick_and_the_plan_are_checked, http
//!  12 the steps are not checked against the models   -> the_pick_and_the_plan_are_checked
//!  13 a stuck engine does not stop the run           -> an_engine_that_does_not_stop_blocks_the_next_start
//!  14 the seconds are not checked against the models -> the_pick_and_the_plan_are_checked
//!  15 a failed first clip stops the second           -> a_failing_engine_does_not_stop_the_other_clip
//!  16 Create video is not blocked by the comparison  -> http
//!  17 the comparison starts over a Create video job  -> http
//!  18 a model in use can be deleted                  -> http
//!  19 the clips are written to the history folder    -> http
//!  20 the two clips are served swapped               -> http
//!  21 the long-run confirmation is not required      -> http

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use axum::http::{HeaderMap, StatusCode};
use serde_json::json;

use super::video::*;
use crate::server::Shared;

pub(super) const SECRET: &str = "SECRET-PROMPT-MARKER-7731";

/// A video engine that makes a clip that depends on the model folder name and the request, so a swapped clip is seen.
#[derive(Default)]
pub(super) struct FakeVid {
    pub calls: Mutex<Vec<(String, VidReq)>>,
    pub(super) inflight: AtomicUsize,
    pub max_inflight: AtomicUsize,
    /// sleep per clip (in slices of 5 ms that look at the cancel flag)
    pub step_ms: u64,
    /// the model (folder name) whose clip fails with "boom"
    pub fail: Option<String>,
    pub panic_on: Option<String>,
    /// the model whose engine runs for this many ms, looking at the cancel flag, then makes the clip
    pub hang: Option<(String, u64)>,
    /// the model whose engine runs for this many ms and does NOT look at the cancel flag
    pub deaf: Option<(String, u64)>,
}

struct Dec<'a>(&'a AtomicUsize);

impl Drop for Dec<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The bytes the fake makes for a model folder name and a request.
pub(super) fn bytes_for(name: &str, req: &VidReq) -> Vec<u8> {
    format!("FAKE-MP4|{name}|{}x{}|{}f|{}s|seed{}", req.width, req.height, req.frames, req.steps, req.seed).into_bytes()
}

impl VideoEngine for FakeVid {
    fn generate(&self, dir: &Path, req: &VidReq, cancel: &AtomicBool, progress: &dyn Fn(VidProgress)) -> Result<VidOut, String> {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        self.calls.lock().unwrap().push((name.clone(), req.clone()));
        let now = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_inflight.fetch_max(now, Ordering::SeqCst);
        let _dec = Dec(&self.inflight);
        progress(VidProgress { stage: "denoise", step: 0, steps: req.steps });
        if self.panic_on.as_deref() == Some(name.as_str()) {
            panic!("fake engine panic");
        }
        for _ in 0..(self.step_ms / 5) {
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        if self.fail.as_deref() == Some(name.as_str()) {
            return Err("boom".into());
        }
        if let Some((m, ms)) = &self.hang {
            if *m == name {
                for _ in 0..(*ms / 5) {
                    if cancel.load(Ordering::SeqCst) {
                        return Err("cancelled".into());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
        if let Some((m, ms)) = &self.deaf {
            if *m == name {
                std::thread::sleep(Duration::from_millis(*ms));
            }
        }
        Ok(VidOut { bytes: bytes_for(&name, req), mime: "video/mp4".into(), frames: req.frames, fps: 8, width: req.width, height: req.height })
    }
}

/// The fake host: the models, the switches of the rules Create video decides.
pub(super) struct FakeHost {
    pub infos: Vec<VidInfo>,
    pub engine: Option<Arc<dyn VideoEngine>>,
    pub notice: AtomicBool,
    pub create_busy: AtomicBool,
    /// ids of the models whose memory verdict is "no fit"
    pub no_fit: Mutex<Vec<String>>,
    /// the estimate in seconds per model id (a model that is not here: unknown)
    pub secs: Mutex<Vec<(String, u64)>>,
    pub ram_asked: Mutex<Vec<String>>,
}

impl FakeHost {
    pub fn new(infos: Vec<VidInfo>, engine: Option<Arc<dyn VideoEngine>>) -> FakeHost {
        FakeHost { infos, engine, notice: AtomicBool::new(true), create_busy: AtomicBool::new(false), no_fit: Mutex::new(vec![]), secs: Mutex::new(vec![]), ram_asked: Mutex::new(vec![]) }
    }
}

impl VidHost for FakeHost {
    fn installed(&self, _st: &Shared) -> Vec<VidInfo> {
        self.infos.clone()
    }
    fn engine(&self, _port: u16) -> Option<Arc<dyn VideoEngine>> {
        self.engine.clone()
    }
    fn notice_read(&self, _st: &Shared, _h: &HeaderMap) -> bool {
        self.notice.load(Ordering::SeqCst)
    }
    fn check_prompt(&self, prompt: &str) -> Result<String, (StatusCode, String)> {
        let p = prompt.trim();
        if p.is_empty() {
            return Err((StatusCode::BAD_REQUEST, crate::errcode::coded("err_img_prompt", &[], "Write what the clip should show.")));
        }
        if p.contains("FORBIDDEN") {
            return Err((StatusCode::BAD_REQUEST, crate::errcode::coded("err_img_blocked", &[], "Buriti does not make that.")));
        }
        Ok(p.to_string())
    }
    fn ram_check(&self, _st: &Shared, info: &VidInfo) -> Result<(), String> {
        self.ram_asked.lock().unwrap().push(info.id.clone());
        if self.no_fit.lock().unwrap().contains(&info.id) {
            return Err(crate::errcode::coded("err_cmp_vid_ram", &[info.name.as_str(), "9 GB", "1 GB"], "Not enough free memory."));
        }
        Ok(())
    }
    fn time_verdict(&self, _st: &Shared, info: &VidInfo, _w: u32, _h: u32, _frames: u32, _steps: u32) -> TimeVerdict {
        match self.secs.lock().unwrap().iter().find(|(i, _)| *i == info.id) {
            Some((_, s)) => TimeVerdict { seconds: Some(*s), verdict: if *s > LONG_SECS { "long".into() } else { "short".into() } },
            None => TimeVerdict { seconds: None, verdict: "unknown".into() },
        }
    }
    fn create_busy(&self, _port: u16) -> bool {
        self.create_busy.load(Ordering::SeqCst)
    }
    fn random_seed(&self) -> u64 {
        777
    }
}

pub(super) fn info(id: &str, fps: u32, frames_default: u32, frames_max: u32, sizes: &[(u32, u32)], steps: u32, max_steps: u32) -> VidInfo {
    VidInfo {
        id: id.into(),
        name: format!("Model {id}"),
        dir: PathBuf::from("models").join("videogen").join(id),
        sizes: sizes.to_vec(),
        default_size: sizes[0],
        fps,
        frames_default,
        frames_max,
        steps,
        max_steps,
        guidance: 5.0,
        experimental: false,
        ram_mb: 1000,
        fit: json!({ "verdict": "fits" }),
    }
}

/// X: 8 fps, 24 frames by default, 48 at most (3 s, 6 s); Y: 16 fps, 32 and 64 (2 s, 4 s).
pub(super) fn x() -> VidInfo {
    info("vx", 8, 24, 48, &[(512, 320), (256, 160)], 4, 8)
}
pub(super) fn y() -> VidInfo {
    info("vy", 16, 32, 64, &[(256, 160), (128, 80)], 1, 2)
}

fn model(id: &str, steps: u32, frames: u32) -> VidModel {
    VidModel { id: id.into(), name: format!("Model {id}"), dir: PathBuf::from("models").join(id), steps, frames, fps: 8, guidance: 5.0 }
}

fn params(port: u16) -> VidParams {
    VidParams {
        models: [model("a", 2, 16), model("b", 3, 24)],
        prompt: SECRET.into(),
        width: 64,
        height: 48,
        seed: 42,
        timeout: Duration::from_secs(30),
        grace: Duration::from_secs(5),
        port,
        ram_ok: Arc::new(|_: &str| Ok(())),
    }
}

async fn run_with(p: VidParams, fake: Arc<FakeVid>) -> (VidRunner, Arc<AtomicBool>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let r = VidRunner::new(p, cancel.clone());
    let e: Arc<dyn VideoEngine> = fake;
    r.run(e).await;
    (r, cancel)
}

fn view(r: &VidRunner) -> VidView {
    let h = r.view_handle();
    let v = h.lock().unwrap().clone();
    v
}

fn code_of(e: &Option<String>) -> String {
    e.as_deref().and_then(crate::errcode::code_of).unwrap_or_else(|| format!("not coded: {e:?}"))
}

#[tokio::test]
async fn one_clip_at_a_time_same_seed_and_size() {
    let fake = Arc::new(FakeVid { step_ms: 40, ..Default::default() });
    let (r, _) = run_with(params(41001), fake.clone()).await;
    let v = view(&r);
    assert_eq!(v.status, "done", "{v:?}");
    assert_eq!(fake.max_inflight.load(Ordering::SeqCst), 1, "one model in the engine at a time");
    let calls = fake.calls.lock().unwrap();
    assert_eq!(calls.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), ["a", "b"], "A first, then B");
    assert_eq!((calls[0].1.seed, calls[1].1.seed), (42, 42), "the same seed for both");
    assert_eq!((calls[0].1.width, calls[0].1.height, calls[1].1.width, calls[1].1.height), (64, 48, 64, 48), "the same size for both");
    assert_eq!((calls[0].1.steps, calls[1].1.steps), (2, 3), "the steps of each model");
    assert_eq!((calls[0].1.frames, calls[1].1.frames), (16, 24), "the frames of each model");
    assert!(calls.iter().all(|c| c.1.prompt == SECRET));
    for s in &v.sides {
        assert_eq!((s.status, s.seed, s.width, s.height), ("done", 42, 64, 48));
        assert!(s.total_ms.is_some() && s.bytes.unwrap() > 8 && s.mime.as_deref() == Some("video/mp4"), "the time, the size and the type of the clip are reported");
    }
    assert_eq!((v.sides[0].steps, v.sides[1].steps), (2, 3));
    assert_eq!((v.seed, v.width, v.height), (42, 64, 48));
    // the state the screen polls never carries the prompt
    assert!(!serde_json::to_string(&v).unwrap().contains(SECRET));
}

#[tokio::test]
async fn cancel_stops_the_clip_and_the_second_one() {
    let fake = Arc::new(FakeVid { step_ms: 5000, ..Default::default() });
    let cancel = Arc::new(AtomicBool::new(false));
    let r = VidRunner::new(params(41002), cancel.clone());
    let e: Arc<dyn VideoEngine> = fake.clone();
    let c2 = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        c2.store(true, Ordering::SeqCst);
    });
    let t0 = Instant::now();
    r.run(e).await;
    assert!(t0.elapsed() < Duration::from_secs(3), "the clip in progress was stopped, not waited for: {:?}", t0.elapsed());
    let v = view(&r);
    assert_eq!(v.status, "cancelled", "{v:?}");
    assert_eq!((v.sides[0].status, v.sides[1].status), ("cancelled", "cancelled"));
    assert_eq!(fake.calls.lock().unwrap().len(), 1, "the second model never started");
    let clips = r.clips_handle();
    let none = clips.lock().unwrap().iter().all(|p| p.is_none());
    assert!(none);
}

#[tokio::test]
async fn a_cancel_between_the_two_clips_skips_the_second() {
    let fake = Arc::new(FakeVid { step_ms: 5, ..Default::default() });
    let cancel = Arc::new(AtomicBool::new(true));
    let r = VidRunner::new(params(41003), cancel);
    let e: Arc<dyn VideoEngine> = fake.clone();
    r.run(e).await;
    assert!(fake.calls.lock().unwrap().len() <= 1);
    assert_eq!(view(&r).sides[1].status, "cancelled");
}

#[tokio::test]
async fn a_clip_that_hangs_is_stopped_and_the_other_one_is_still_made() {
    // A's engine would run for 3 s (it looks at the cancel flag); the limit is 150 ms
    let fake = Arc::new(FakeVid { step_ms: 5, hang: Some(("a".into(), 3000)), ..Default::default() });
    let mut p = params(41004);
    p.timeout = Duration::from_millis(150);
    let t0 = Instant::now();
    let (r, _) = run_with(p, fake.clone()).await;
    assert!(t0.elapsed() < Duration::from_millis(2500), "the hard limit stopped it: {:?}", t0.elapsed());
    let v = view(&r);
    assert_eq!(v.sides[0].status, "failed", "{v:?}");
    assert_eq!(code_of(&v.sides[0].error), "err_cmp_vid_timeout");
    assert_eq!(v.sides[1].status, "done", "the second model is still made: it is the comparison");
    assert_eq!(v.status, "failed");
    let clips = r.clips_handle();
    let (a_none, b_some) = {
        let g = clips.lock().unwrap();
        (g[0].is_none(), g[1].is_some())
    };
    assert!(a_none && b_some);
}

#[tokio::test]
async fn an_engine_that_does_not_stop_blocks_the_next_start() {
    // A's engine ignores the cancel flag for 700 ms; the limit is 100 ms and the grace 100 ms
    let fake = Arc::new(FakeVid { step_ms: 5, deaf: Some(("a".into(), 700)), ..Default::default() });
    let mut p = params(41005);
    p.timeout = Duration::from_millis(100);
    p.grace = Duration::from_millis(100);
    let (r, _) = run_with(p, fake.clone()).await;
    let v = view(&r);
    assert_eq!(v.sides[0].status, "failed", "{v:?}");
    assert_eq!(code_of(&v.sides[0].error), "err_cmp_vid_stuck");
    assert_eq!(fake.calls.lock().unwrap().len(), 1, "B never starts on top of an engine that still holds A");
    assert_eq!(v.sides[1].status, "cancelled");
    assert_eq!(v.status, "failed");
    assert!(any_running_on(41005), "the engine still holds the clip: the next start is refused");
    assert!(!any_running_on(41006), "the busy state is per server");
    for _ in 0..100 {
        if !any_running_on(41005) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!any_running_on(41005), "when the engine returns the state is free again");
}

#[tokio::test]
async fn a_failing_engine_does_not_stop_the_other_clip() {
    let fake = Arc::new(FakeVid { step_ms: 5, fail: Some("a".into()), ..Default::default() });
    let (r, _) = run_with(params(41007), fake.clone()).await;
    let v = view(&r);
    assert_eq!(v.sides[0].status, "failed");
    assert_eq!(code_of(&v.sides[0].error), "err_vid_failed");
    assert!(v.sides[0].error.as_deref().unwrap().contains("boom"));
    assert_eq!(v.sides[1].status, "done", "{v:?}");
    assert_eq!(v.status, "failed");
    // a panic of the engine is an error of that clip, not a crash
    let fake = Arc::new(FakeVid { step_ms: 5, panic_on: Some("b".into()), ..Default::default() });
    let (r, _) = run_with(params(41008), fake).await;
    let v = view(&r);
    assert_eq!((v.sides[0].status, v.sides[1].status), ("done", "failed"), "{v:?}");
    assert!(v.sides[1].error.as_deref().unwrap().contains("stopped unexpectedly"));
}

#[tokio::test]
async fn the_memory_verdict_is_read_before_each_clip() {
    let asked = Arc::new(Mutex::new(Vec::<String>::new()));
    let a2 = asked.clone();
    let mut p = params(41009);
    p.ram_ok = Arc::new(move |id: &str| {
        a2.lock().unwrap().push(id.to_string());
        if id == "b" {
            Err(crate::errcode::coded("err_cmp_vid_ram", &["Model b", "4 GB", "1 GB"], "Not enough free memory for Model b."))
        } else {
            Ok(())
        }
    });
    let fake = Arc::new(FakeVid { step_ms: 5, ..Default::default() });
    let (r, _) = run_with(p, fake.clone()).await;
    let v = view(&r);
    assert_eq!(*asked.lock().unwrap(), ["a", "b"], "the verdict of each model is read right before its clip");
    assert_eq!(v.sides[0].status, "done");
    assert_eq!((v.sides[1].status, code_of(&v.sides[1].error).as_str()), ("failed", "err_cmp_vid_ram"));
    assert_eq!(fake.calls.lock().unwrap().len(), 1, "a model that does not fit never reaches the engine");
}

#[tokio::test]
async fn the_clips_are_kept_in_memory_in_the_right_order() {
    let fake = Arc::new(FakeVid { step_ms: 5, ..Default::default() });
    let (r, _) = run_with(params(41010), fake.clone()).await;
    let clips = r.clips_handle();
    let clips = clips.lock().unwrap();
    let (ca, cb) = (clips[0].clone().unwrap(), clips[1].clone().unwrap());
    let calls = fake.calls.lock().unwrap();
    assert_eq!(ca.bytes, bytes_for("a", &calls[0].1), "side 0 is the clip of model A");
    assert_eq!(cb.bytes, bytes_for("b", &calls[1].1), "side 1 is the clip of model B");
    assert_ne!(ca.bytes, cb.bytes);
    assert_eq!(ca.mime, "video/mp4");
    // the prompt is not in what is kept
    for c in [&ca, &cb] {
        assert!(!c.bytes.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()));
    }
}

fn code(e: Result<Plan, String>) -> String {
    match e {
        Ok(p) => format!("ok {}x{} {:.1}s {:?} {:?}", p.size.0, p.size.1, p.seconds, p.frames, p.steps),
        Err(m) => crate::errcode::code_of(&m).unwrap_or_else(|| format!("not coded: {m}")),
    }
}

#[test]
fn the_pick_and_the_plan_are_checked() {
    assert!(check_pick("a", "b").is_ok());
    assert_eq!(crate::errcode::code_of(&check_pick("a", "a").unwrap_err()).as_deref(), Some("err_cmp_vid_same"));
    assert_eq!(crate::errcode::code_of(&check_pick("a", "  ").unwrap_err()).as_deref(), Some("err_cmp_vid_pick"));
    assert_eq!(crate::errcode::code_of(&check_pick("", "b").unwrap_err()).as_deref(), Some("err_cmp_vid_pick"));
    let (x, y) = (x(), y());
    // defaults: the first size of A that B makes (512x320 is not Y's), the shorter default length (X 3.0 s, Y 2.0 s) as frames of each model, the default steps
    assert_eq!(code(plan(&x, &y, None, None, None, None)), "ok 256x160 2.0s [16, 32] [4, 1]");
    // Y first: its own default size, B makes it too
    assert_eq!(code(plan(&y, &x, None, None, None, None)), "ok 256x160 2.0s [32, 16] [1, 4]");
    assert_eq!(code(plan(&x, &y, Some((256, 160)), Some(4.0), Some(8), Some(2))), "ok 256x160 4.0s [32, 64] [8, 2]");
    // a size one of them does not make
    assert_eq!(code(plan(&x, &y, Some((512, 320)), None, None, None)), "err_cmp_vid_size");
    assert_eq!(code(plan(&x, &y, Some((128, 80)), None, None, None)), "err_cmp_vid_size");
    // the seconds: X makes 6 s at most, Y 4 s: 5 s is too long for Y (80 frames at 16 fps)
    assert_eq!(code(plan(&x, &y, None, Some(5.0), None, None)), "err_cmp_vid_seconds");
    assert_eq!(code(plan(&x, &y, None, Some(0.0), None, None)), "err_cmp_vid_seconds_bad");
    assert_eq!(code(plan(&x, &y, None, Some(f32::NAN), None, None)), "err_cmp_vid_seconds_bad");
    assert_eq!(max_seconds(&x, &y), 4.0);
    assert_eq!(default_seconds(&x, &y), 2.0);
    // the steps are those of each model
    assert_eq!(code(plan(&x, &y, None, None, None, Some(3))), "err_cmp_vid_steps", "Y works in 1 to 2 steps");
    assert_eq!(code(plan(&x, &y, None, None, Some(0), None)), "err_cmp_vid_steps");
    assert_eq!(code(plan(&x, &y, None, None, Some(9), None)), "err_cmp_vid_steps");
    // two models with no size in common
    let z = info("vz", 8, 24, 48, &[(1024, 576)], 1, 2);
    assert_eq!(code(plan(&z, &y, None, None, None, None)), "err_cmp_vid_nosize");
    assert_eq!(parse_size("832x480"), Some((832, 480)));
    assert_eq!(parse_size("832"), None);
    assert_eq!(parse_size("0x480"), None);
}

#[test]
fn a_long_estimate_is_recognised() {
    let t = |s: Option<u64>| TimeVerdict { seconds: s, verdict: "x".into() };
    assert!(!is_long(&[t(Some(600)), t(None)]), "ten minutes exactly is not long; unknown is not long");
    assert!(is_long(&[t(Some(60)), t(Some(601))]));
    assert!(is_long(&[t(Some(7200)), t(Some(60))]), "either model makes it long");
}

#[test]
fn owner_only_refuses_the_network() {
    let mut h = axum::http::HeaderMap::new();
    assert!(owner_only(&h).is_ok());
    h.insert("x-buriti-remote", "1".parse().unwrap());
    let (code, msg) = owner_only(&h).unwrap_err();
    assert_eq!(code, axum::http::StatusCode::FORBIDDEN);
    assert_eq!(crate::errcode::code_of(&msg).as_deref(), Some("err_cmp_vid_owner"));
}
