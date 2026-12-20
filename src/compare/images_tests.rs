//! Unit tests of the image comparison with a FAKE image engine (no model, no GPU). Every rule has a planted bug
//! (`BURITI_PLANT_A20_CMPIMG=<n>`, test builds only) that at least one test must catch (the HTTP ones are in `images_http_tests.rs`):
//!   1 both models draw at the same moment            -> one_picture_at_a_time_same_seed_and_size
//!   2 model B gets another seed than model A         -> one_picture_at_a_time_same_seed_and_size
//!   3 the cancel flag is not looked at               -> cancel_stops_the_picture_and_the_second_one
//!   4 no time limit on a picture                     -> a_picture_that_hangs_is_stopped_and_the_other_one_is_still_drawn
//!   5 a picture still inside the engine is not busy  -> an_engine_that_does_not_stop_blocks_the_next_start
//!   6 the blocklist is ignored                       -> http: the_image_compare_routes_through_http
//!   7 the notice is not enforced                     -> http
//!   8 the same model may be chosen twice             -> the_pick_and_the_plan_are_checked, http
//!   9 the memory verdict is not read                 -> the_memory_verdict_is_read_before_each_picture, http
//!  10 the owner check lets a network request through -> owner_only_refuses_the_network, http
//!  11 the size is not checked against the models     -> the_pick_and_the_plan_are_checked, http
//!  12 the steps are not checked against the models   -> the_pick_and_the_plan_are_checked
//!  13 a stuck engine does not stop the run           -> an_engine_that_does_not_stop_blocks_the_next_start
//!  14 the prompt is written into the PNG             -> the_pictures_are_kept_in_memory_without_the_prompt
//!  15 a failed first picture stops the second        -> a_failing_engine_does_not_stop_the_other_picture
//!  16 Create image is not blocked by the comparison  -> http
//!  17 the comparison starts over a Create image job  -> http
//!  18 a model in use can be deleted                  -> http
//!  19 the pictures are written to the history folder -> http
//!  20 the two pictures are served swapped            -> http

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use super::images::*;
use crate::imagegen::{
    catalog::{self, ImgEntry, ImgFile},
    GenRequest, GenResult, ImageBackend, Progress,
};

pub(super) const SECRET: &str = "SECRET-PROMPT-MARKER-5512";

/// An image engine that draws a picture that depends on the model folder name, so a swapped picture is seen.
#[derive(Default)]
pub(super) struct FakeImg {
    pub calls: Mutex<Vec<(String, GenRequest)>>,
    pub(super) inflight: AtomicUsize,
    pub max_inflight: AtomicUsize,
    /// sleep per picture (in slices of 5 ms that look at the cancel flag)
    pub step_ms: u64,
    /// reported to `imagegen::loadclock` as the time the model took to load (0 = nothing reported)
    pub load_ms: u64,
    /// the model (folder name) whose picture fails with "boom"
    pub fail: Option<String>,
    pub panic_on: Option<String>,
    /// the model whose engine runs for this many ms, looking at the cancel flag, then draws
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

/// The picture the fake draws for a model folder name.
pub(super) fn rgb_for(name: &str, size: u32) -> Vec<u8> {
    let h: usize = name.bytes().map(|b| b as usize).sum();
    (0..(size * size * 3) as usize).map(|i| (h * 7 + i * 3) as u8).collect()
}

impl ImageBackend for FakeImg {
    fn generate(&self, model_path: &Path, req: &GenRequest, cancel: &AtomicBool, progress: &dyn Fn(Progress)) -> Result<GenResult, String> {
        let name = model_path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        self.calls.lock().unwrap().push((name.clone(), req.clone()));
        let now = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_inflight.fetch_max(now, Ordering::SeqCst);
        let _dec = Dec(&self.inflight);
        progress(Progress { stage: "unet", step: 0, steps: req.steps });
        if self.load_ms > 0 {
            crate::imagegen::loadclock::add(Duration::from_millis(self.load_ms));
        }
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
        Ok(GenResult { rgb: rgb_for(&name, req.width), width: req.width, height: req.height })
    }
}

fn model(id: &str, steps: u32) -> ImgModel {
    ImgModel { id: id.into(), name: format!("Model {id}"), dir: PathBuf::from("models").join(id), steps, guidance: 0.0 }
}

fn params(port: u16) -> ImgParams {
    ImgParams {
        models: [model("a", 2), model("b", 3)],
        prompt: SECRET.into(),
        size: 8,
        seed: 42,
        fast_decode: true,
        timeout: Duration::from_secs(30),
        grace: Duration::from_secs(5),
        port,
        ram_ok: Arc::new(|_: &str| Ok(())),
    }
}

async fn run_with(p: ImgParams, fake: Arc<FakeImg>) -> (ImgRunner, Arc<AtomicBool>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let r = ImgRunner::new(p, cancel.clone());
    let be: Arc<dyn ImageBackend> = fake;
    r.run(be).await;
    (r, cancel)
}

fn view(r: &ImgRunner) -> ImgView {
    let h = r.view_handle();
    let v = h.lock().unwrap().clone();
    v
}

fn code_of(e: &Option<String>) -> String {
    e.as_deref().and_then(crate::errcode::code_of).unwrap_or_else(|| format!("not coded: {e:?}"))
}

type BoolFuture = std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send>>;

/// A27-E7. Planted (`BURITI_PLANT_A27_E7`): 6 = the runner never asks to free the chat model, 7 = it does not say it did, 10 = the draw
/// time includes the load time.
#[tokio::test]
async fn the_chat_model_is_freed_before_the_picture_that_needs_it() {
    let asked: Arc<Mutex<Vec<String>>> = Arc::default();
    let log = asked.clone();
    let free: FreeChat = Arc::new(move |id: String| -> BoolFuture {
        log.lock().unwrap().push(id.clone());
        Box::pin(async move { id == "b" })
    });
    let fake = Arc::new(FakeImg { step_ms: 40, load_ms: 10, ..Default::default() });
    let r = ImgRunner::new(params(40021), Arc::new(AtomicBool::new(false))).with_free_chat(free, false);
    r.run(fake.clone()).await;
    assert_eq!(*asked.lock().unwrap(), ["a", "b"], "asked before each picture");
    let v = view(&r);
    assert!(v.chat_unloaded, "{v:?}");
    for s in &v.sides {
        let (total, load, draw) = (s.total_ms.unwrap(), s.load_ms.unwrap(), s.draw_ms.unwrap());
        assert_eq!(load, 10, "the spans of this picture only: {v:?}");
        assert_eq!(load + draw, total, "{v:?}");
    }
    // nothing freed: the view does not claim it, and an engine that measures nothing gives no split
    let free: FreeChat = Arc::new(|_: String| -> BoolFuture { Box::pin(async { false }) });
    let r = ImgRunner::new(params(40022), Arc::new(AtomicBool::new(false))).with_free_chat(free, false);
    r.run(Arc::new(FakeImg { step_ms: 5, ..Default::default() })).await;
    let v = view(&r);
    assert!(!v.chat_unloaded);
    assert_eq!((v.sides[0].load_ms, v.sides[0].draw_ms), (None, None), "{v:?}");
}

#[tokio::test]
async fn one_picture_at_a_time_same_seed_and_size() {
    let fake = Arc::new(FakeImg { step_ms: 40, ..Default::default() });
    let (r, _) = run_with(params(40001), fake.clone()).await;
    let v = view(&r);
    assert_eq!(v.status, "done", "{v:?}");
    assert_eq!(fake.max_inflight.load(Ordering::SeqCst), 1, "one model in the engine at a time");
    let calls = fake.calls.lock().unwrap();
    assert_eq!(calls.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), ["a", "b"], "A first, then B");
    assert_eq!((calls[0].1.seed, calls[1].1.seed), (42, 42), "the same seed for both");
    assert_eq!((calls[0].1.width, calls[0].1.height, calls[1].1.width, calls[1].1.height), (8, 8, 8, 8), "the same size for both");
    assert_eq!((calls[0].1.steps, calls[1].1.steps), (2, 3), "the steps of each model");
    assert!(calls.iter().all(|c| c.1.prompt == SECRET && c.1.negative_prompt.is_none() && c.1.fast_decode));
    for s in &v.sides {
        assert_eq!((s.status, s.seed, s.size), ("done", 42, 8));
        assert!(s.total_ms.is_some() && s.png_bytes.unwrap() > 8, "the time and the size of the picture are reported");
    }
    assert_eq!((v.sides[0].steps, v.sides[1].steps), (2, 3));
    assert_eq!((v.seed, v.size, v.decoder), (42, 8, "fast"));
    // the state the screen polls never carries the prompt
    assert!(!serde_json::to_string(&v).unwrap().contains(SECRET));
}

#[tokio::test]
async fn cancel_stops_the_picture_and_the_second_one() {
    let fake = Arc::new(FakeImg { step_ms: 5000, ..Default::default() });
    let cancel = Arc::new(AtomicBool::new(false));
    let r = ImgRunner::new(params(40002), cancel.clone());
    let be: Arc<dyn ImageBackend> = fake.clone();
    let c2 = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        c2.store(true, Ordering::SeqCst);
    });
    let t0 = Instant::now();
    r.run(be).await;
    assert!(t0.elapsed() < Duration::from_secs(3), "the picture in progress was stopped, not waited for: {:?}", t0.elapsed());
    let v = view(&r);
    assert_eq!(v.status, "cancelled", "{v:?}");
    assert_eq!((v.sides[0].status, v.sides[1].status), ("cancelled", "cancelled"));
    assert_eq!(fake.calls.lock().unwrap().len(), 1, "the second model never started");
    let pics = r.pics_handle();
    let none = pics.lock().unwrap().iter().all(|p| p.is_none());
    assert!(none);
}

#[tokio::test]
async fn a_cancel_between_the_two_pictures_skips_the_second() {
    // the first picture is over when the flag is set: the second one must not start
    let fake = Arc::new(FakeImg { step_ms: 5, ..Default::default() });
    let cancel = Arc::new(AtomicBool::new(true));
    let r = ImgRunner::new(params(40003), cancel);
    let be: Arc<dyn ImageBackend> = fake.clone();
    r.run(be).await;
    assert!(fake.calls.lock().unwrap().len() <= 1);
    assert_eq!(view(&r).sides[1].status, "cancelled");
}

#[tokio::test]
async fn a_picture_that_hangs_is_stopped_and_the_other_one_is_still_drawn() {
    // A's engine would run for 3 s (it looks at the cancel flag); the limit is 150 ms
    let fake = Arc::new(FakeImg { step_ms: 5, hang: Some(("a".into(), 3000)), ..Default::default() });
    let mut p = params(40004);
    p.timeout = Duration::from_millis(150);
    let t0 = Instant::now();
    let (r, _) = run_with(p, fake.clone()).await;
    assert!(t0.elapsed() < Duration::from_millis(2500), "the hard limit stopped it: {:?}", t0.elapsed());
    let v = view(&r);
    assert_eq!(v.sides[0].status, "failed", "{v:?}");
    assert_eq!(code_of(&v.sides[0].error), "err_cmp_img_timeout");
    assert_eq!(v.sides[1].status, "done", "the second model is still drawn: it is the comparison");
    assert_eq!(v.status, "failed");
    let pics = r.pics_handle();
    let (a_none, b_some) = {
        let g = pics.lock().unwrap();
        (g[0].is_none(), g[1].is_some())
    };
    assert!(a_none && b_some);
}

#[tokio::test]
async fn an_engine_that_does_not_stop_blocks_the_next_start() {
    // A's engine ignores the cancel flag for 700 ms; the limit is 100 ms and the grace 100 ms
    let fake = Arc::new(FakeImg { step_ms: 5, deaf: Some(("a".into(), 700)), ..Default::default() });
    let mut p = params(40005);
    p.timeout = Duration::from_millis(100);
    p.grace = Duration::from_millis(100);
    let (r, _) = run_with(p, fake.clone()).await;
    let v = view(&r);
    assert_eq!(v.sides[0].status, "failed", "{v:?}");
    assert_eq!(code_of(&v.sides[0].error), "err_cmp_img_stuck");
    assert_eq!(fake.calls.lock().unwrap().len(), 1, "B never starts on top of an engine that still holds A");
    assert_eq!(v.sides[1].status, "cancelled");
    assert_eq!(v.status, "failed");
    assert!(any_running_on(40005), "the engine still holds the picture: the next start is refused");
    assert!(!any_running_on(40006), "the busy state is per server");
    for _ in 0..100 {
        if !any_running_on(40005) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!any_running_on(40005), "when the engine returns the state is free again");
}

#[tokio::test]
async fn a_failing_engine_does_not_stop_the_other_picture() {
    let fake = Arc::new(FakeImg { step_ms: 5, fail: Some("a".into()), ..Default::default() });
    let (r, _) = run_with(params(40007), fake.clone()).await;
    let v = view(&r);
    assert_eq!(v.sides[0].status, "failed");
    assert_eq!(code_of(&v.sides[0].error), "err_img_failed");
    assert!(v.sides[0].error.as_deref().unwrap().contains("boom"));
    assert_eq!(v.sides[1].status, "done", "{v:?}");
    assert_eq!(v.status, "failed");
    // a panic of the engine is an error of that picture, not a crash
    let fake = Arc::new(FakeImg { step_ms: 5, panic_on: Some("b".into()), ..Default::default() });
    let (r, _) = run_with(params(40008), fake).await;
    let v = view(&r);
    assert_eq!((v.sides[0].status, v.sides[1].status), ("done", "failed"), "{v:?}");
    assert!(v.sides[1].error.as_deref().unwrap().contains("stopped unexpectedly"));
}

#[tokio::test]
async fn the_memory_verdict_is_read_before_each_picture() {
    let asked = Arc::new(Mutex::new(Vec::<String>::new()));
    let a2 = asked.clone();
    let mut p = params(40009);
    p.ram_ok = Arc::new(move |id: &str| {
        a2.lock().unwrap().push(id.to_string());
        if id == "b" {
            Err(crate::errcode::coded("err_cmp_img_ram", &["Model b", "4 GB", "1 GB"], "Not enough free memory for Model b: it needs about 4 GB and 1 GB can be used now. Close other programs and try again."))
        } else {
            Ok(())
        }
    });
    let fake = Arc::new(FakeImg { step_ms: 5, ..Default::default() });
    let (r, _) = run_with(p, fake.clone()).await;
    let v = view(&r);
    assert_eq!(*asked.lock().unwrap(), ["a", "b"], "the verdict of each model is read right before its picture");
    assert_eq!(v.sides[0].status, "done");
    assert_eq!((v.sides[1].status, code_of(&v.sides[1].error).as_str()), ("failed", "err_cmp_img_ram"));
    assert_eq!(fake.calls.lock().unwrap().len(), 1, "a model that does not fit never reaches the engine");
}

#[tokio::test]
async fn the_pictures_are_kept_in_memory_without_the_prompt() {
    let fake = Arc::new(FakeImg { step_ms: 5, ..Default::default() });
    let (r, _) = run_with(params(40010), fake).await;
    let pics = r.pics_handle();
    let pics = pics.lock().unwrap();
    let (pa, pb) = (pics[0].clone().unwrap(), pics[1].clone().unwrap());
    for p in [&pa, &pb] {
        assert_eq!(&p[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a], "a PNG");
        assert!(!p.windows(SECRET.len()).any(|w| w == SECRET.as_bytes()), "the prompt is not written into the picture");
    }
    assert_eq!(pa.as_slice(), crate::imagegen::png::encode(&rgb_for("a", 8), 8, 8, None).unwrap().as_slice(), "side 0 is the picture of model A");
    assert_eq!(pb.as_slice(), crate::imagegen::png::encode(&rgb_for("b", 8), 8, 8, None).unwrap().as_slice(), "side 1 is the picture of model B");
    assert_ne!(pa.as_slice(), pb.as_slice());
}

static X: ImgEntry = ImgEntry {
    id: "cmpimg-x",
    name: "Model X",
    family: "TEST",
    files: &[ImgFile { name: "m.safetensors", url: "https://huggingface.co/t/x/resolve/0/m.safetensors", size: 1, sha256: "11" }],
    license: "t",
    license_url: "https://example.org",
    license_note: "t",
    min_ram_mb: 100,
    default_steps: 4,
    max_steps: 8,
    default_size: 512,
    sizes: &[512, 256],
    guidance: 0.0,
    speed_note: "t",
    experimental: false,
};
static Y: ImgEntry = ImgEntry {
    id: "cmpimg-y",
    name: "Model Y",
    family: "TEST",
    files: &[ImgFile { name: "m.safetensors", url: "https://huggingface.co/t/y/resolve/0/m.safetensors", size: 1, sha256: "22" }],
    license: "t",
    license_url: "https://example.org",
    license_note: "t",
    min_ram_mb: 100,
    default_steps: 1,
    max_steps: 2,
    default_size: 256,
    sizes: &[256, 128],
    guidance: 0.0,
    speed_note: "t",
    experimental: false,
};

fn code(e: Result<(u32, [u32; 2]), String>) -> String {
    match e {
        Ok(v) => format!("ok {v:?}"),
        Err(m) => crate::errcode::code_of(&m).unwrap_or_else(|| format!("not coded: {m}")),
    }
}

#[test]
fn the_pick_and_the_plan_are_checked() {
    assert!(check_pick("a", "b").is_ok());
    assert_eq!(crate::errcode::code_of(&check_pick("a", "a").unwrap_err()).as_deref(), Some("err_cmp_img_same"));
    assert_eq!(crate::errcode::code_of(&check_pick("a", "  ").unwrap_err()).as_deref(), Some("err_cmp_img_pick"));
    assert_eq!(crate::errcode::code_of(&check_pick("", "b").unwrap_err()).as_deref(), Some("err_cmp_img_pick"));
    // defaults: the default of A when B accepts it, else the first size of A that B accepts; the default steps of each model
    assert_eq!(code(plan(&X, &Y, None, None, None)), "ok (256, [4, 1])", "512 is not accepted by Y: the first common size");
    assert_eq!(code(plan(&Y, &X, None, None, None)), "ok (256, [1, 4])");
    assert_eq!(code(plan(&X, &Y, Some(256), Some(8), Some(2))), "ok (256, [8, 2])");
    // a size one of them does not draw
    assert_eq!(code(plan(&X, &Y, Some(512), None, None)), "err_cmp_img_size");
    assert_eq!(code(plan(&X, &Y, Some(128), None, None)), "err_cmp_img_size");
    // the steps are those of each model
    assert_eq!(code(plan(&X, &Y, None, None, Some(3))), "err_cmp_img_steps", "Y draws in 1 to 2 steps");
    assert_eq!(code(plan(&X, &Y, None, Some(0), None)), "err_cmp_img_steps");
    assert_eq!(code(plan(&X, &Y, None, Some(9), None)), "err_cmp_img_steps");
    // two models with no size in common
    assert_eq!(code(plan(&catalog::TEST_HUGE, &Y, Some(256), None, None)), "ok (256, [1, 1])");
    static Z: ImgEntry = ImgEntry { id: "cmpimg-z", name: "Model Z", sizes: &[1024], default_size: 1024, ..ZBASE };
    assert_eq!(code(plan(&Z, &Y, None, None, None)), "err_cmp_img_nosize");
}

const ZBASE: ImgEntry = ImgEntry {
    id: "z",
    name: "z",
    family: "TEST",
    files: &[],
    license: "t",
    license_url: "https://example.org",
    license_note: "t",
    min_ram_mb: 100,
    default_steps: 1,
    max_steps: 2,
    default_size: 1024,
    sizes: &[1024],
    guidance: 0.0,
    speed_note: "t",
    experimental: false,
};

#[test]
fn owner_only_refuses_the_network() {
    let mut h = axum::http::HeaderMap::new();
    assert!(owner_only(&h).is_ok());
    h.insert("x-buriti-remote", "1".parse().unwrap());
    let (code, msg) = owner_only(&h).unwrap_err();
    assert_eq!(code, axum::http::StatusCode::FORBIDDEN);
    assert_eq!(crate::errcode::code_of(&msg).as_deref(), Some("err_cmp_img_owner"));
}
