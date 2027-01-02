//! a76: a size below the smallest one that gives a picture is ACCEPTED and WARNED about, never refused (owner, 2027-01-01), through
//! real HTTP with the fake backend (no engine, no model, no weights). The rule itself is `catalog::below_min_size` (tested in
//! `catalog.rs`). `BURITI_PLANT_A76_VIDSIZE=<n>` plants a defect in the real code (see `catalog::size_plant`); the comments name the
//! tests that must fail. The test model `test-vid` has the minimum 64x32 and the small size 32x32.

use super::*;

fn warning_code(v: &Value) -> Option<String> {
    v.as_str().and_then(crate::errcode::code_of)
}

/// Fails with `=6` (the small sizes are not marked) and `=1` (nothing is ever small).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a76_the_catalog_lists_the_small_sizes_apart_and_marks_them() {
    let r = rig(0).await;
    let c = r.getj("/videogen/catalog").await;
    let list = c["entries"].as_array().unwrap();
    let wan = list.iter().find(|e| e["id"] == "wan2.2-ti2v-5b").unwrap();
    assert_eq!(wan["min_size"], "480x256");
    assert_eq!(wan["sizes_small"], json!(["160x96", "320x192"]));
    // `sizes` keeps only the sizes that give a picture: the Compare screen and the "Help us" battery read that list
    assert_eq!(wan["sizes"], json!(["480x256", "640x352", "832x480"]));
    let marks: Vec<(&str, bool)> = wan["size_marks"].as_array().unwrap().iter().map(|m| (m["size"].as_str().unwrap(), m["below_min"].as_bool().unwrap())).collect();
    assert_eq!(marks, [("160x96", true), ("320x192", true), ("480x256", false), ("640x352", false), ("832x480", false)]);
    let t = list.iter().find(|e| e["id"] == "test-vid").unwrap();
    assert_eq!((t["min_size"].as_str(), t["sizes_small"].clone()), (Some("64x32"), json!(["32x32"])));
    assert_eq!(t["size_marks"][0], json!({ "size": "32x32", "tokens_per_frame": 1, "below_min": true }));
    // the text about the speed no longer says that only tiny clips are realistic: it names the measured runs and the tiles
    let note = wan["speed_note"].as_str().unwrap();
    assert!(note.contains("75 minutes") && note.contains("repeated tiles") && !note.contains("tiny clips"), "{note}");
}

/// Fails with `=7` (the estimate forgets the warning), `=5` (a small size is refused), `=1` and `=2` (160x96 has both sides smaller, so
/// `=2` is caught by the 448x... cases of the unit test, and here by 32x32 of the test model, whose height equals the minimum).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a76_the_estimate_of_a_small_size_carries_the_warning_and_is_not_refused() {
    let r = rig(0).await;
    let (s, b) = r.get("/videogen/estimate?model=wan2.2-ti2v-5b&size=160x96&frames=5&steps=2").await;
    assert_eq!(s, 200, "a small size is not refused: {b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    let w = v["size_warning"].as_str().expect("the warning");
    assert_eq!(crate::errcode::code_of(w).as_deref(), Some("err_vid_small_size"));
    assert_eq!(crate::errcode::parse(w).unwrap().1, vec!["160x96".to_string(), "480x256".to_string()]);
    assert_eq!(v["time"]["tokens"].as_u64(), Some(30), "the verdicts are still given");
    assert!(v["fit"]["verdict"].is_string());
    for size in ["480x256", "640x352"] {
        let v = r.getj(&format!("/videogen/estimate?model=wan2.2-ti2v-5b&size={size}&frames=9&steps=30")).await;
        assert_eq!(v["size_warning"], Value::Null, "{size}");
        assert!(v["time"]["total_s"].as_u64().unwrap() > 0);
    }
    let v = r.getj("/videogen/estimate?model=test-vid&size=32x32&frames=9&steps=2").await;
    assert_eq!(warning_code(&v["size_warning"]).as_deref(), Some("err_vid_small_size"), "{v}");
    // a size the model does not list at all is still refused
    let (s, b) = r.get("/videogen/estimate?model=wan2.2-ti2v-5b&size=512x288").await;
    assert_eq!((s, code(&b).as_str()), (400, "err_vid_param"), "{b}");
}

/// Fails with `=3` (the job status forgets the warning), `=5` (refused) and `=1`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a76_a_clip_of_a_small_size_runs_and_its_status_carries_the_warning() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let (s, b) = r.post("/videogen/generate", &req(json!({ "size": "32x32" }))).await;
    assert_eq!(s, 200, "a small size is not refused: {b}");
    let first: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(warning_code(&first["size_warning"]).as_deref(), Some("err_vid_small_size"), "the answer of generate: {first}");
    let done = r.wait_state(&["done"], 20).await;
    assert_eq!(warning_code(&done["size_warning"]).as_deref(), Some("err_vid_small_size"), "the finished job still says it: {done}");
    assert_eq!(crate::errcode::parse(done["size_warning"].as_str().unwrap()).unwrap().1, vec!["32x32".to_string(), "64x32".to_string()]);
    assert_eq!((done["width"].as_u64(), done["height"].as_u64(), done["has_result"].clone()), (Some(32), Some(32), json!(true)));
    let last = r.backend.last.lock().unwrap().clone().unwrap();
    assert_eq!((last.width, last.height), (32, 32), "the engine made the size that was asked for");
    // a size that gives a picture has no warning, and an idle server has none either
    let ok = r.make(json!({})).await;
    assert_eq!(ok["size_warning"], Value::Null, "{ok}");
    let idle = rig(0).await;
    assert_eq!(idle.getj("/videogen/job").await["size_warning"], Value::Null);
}

/// Fails with `=4` (the `/v1/videos` object forgets the warning), `=5` and `=1`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a76_v1_videos_accepts_a_small_size_and_says_so_in_english() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let call = |method: reqwest::Method, path: String, body: Option<Value>| {
        let port = r.port;
        async move {
            let mut q = client().request(method, format!("http://127.0.0.1:{port}/v1{path}")).header("Authorization", format!("Bearer {KEY}"));
            if let Some(b) = &body {
                q = q.json(b);
            }
            let a = q.send().await.unwrap();
            let s = a.status().as_u16();
            (s, serde_json::from_slice::<Value>(&a.bytes().await.unwrap()).unwrap_or(Value::Null))
        }
    };
    let body = |size: &str| json!({ "model": "test-vid", "prompt": "a small red house", "steps": 2, "size": size, "seed": 3 });
    let (s, v) = call(reqwest::Method::POST, "/videos".into(), Some(body("32x32"))).await;
    assert_eq!(s, 200, "a small size is not refused: {v}");
    let w = v["warning"].as_str().expect("the warning of the video object");
    assert!(w.contains("64x32") && w.contains("32x32") && w.contains("repeated tiles"), "{w}");
    assert!(crate::errcode::code_of(w).is_none(), "plain English for other programs, not a coded message: {w}");
    let id = v["id"].as_str().unwrap().to_string();
    let t0 = Instant::now();
    let done = loop {
        let (s, v) = call(reqwest::Method::GET, format!("/videos/{id}"), None).await;
        assert_eq!(s, 200, "{v}");
        if v["status"] != "in_progress" {
            break v;
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "{v}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!((done["status"].as_str(), done["size"].as_str()), (Some("completed"), Some("32x32")), "{done}");
    assert!(done["warning"].as_str().is_some_and(|w| w.contains("repeated tiles")), "{done}");
    let (s, v) = call(reqwest::Method::POST, "/videos".into(), Some(body("64x32"))).await;
    assert_eq!((s, v["warning"].clone()), (200, Value::Null), "{v}");
}
