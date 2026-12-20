//! Image-to-video and the `/v1/videos` routes through real HTTP with the fake backend (no engine, no model, no weights).
//! `BURITI_PLANT_A27_V86=<n>` plants a defect in the real code (see `first_frame::plant`); the comments name the tests that must fail.

use super::*;
use crate::videogen::{real::first_frame_latent, sampler::LatentDims, wanvae::Latents};

/// A data URL of a `w x h` picture of one colour.
fn picture(w: u32, h: u32, rgb: [u8; 3]) -> String {
    let data: Vec<u8> = (0..w * h).flat_map(|_| rgb).collect();
    let png = crate::v1_images::tests::png_bytes(w, h, png::ColorType::Rgb, png::BitDepth::Eight, &data);
    format!("data:image/png;base64,{}", crate::audio::b64_encode(&png))
}

/// Fails with `=1` (the picture is ignored) and `=9` (the recipe does not say so).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_starting_picture_reaches_the_engine_at_the_video_size_and_the_recipe_says_so_without_keeping_it() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    r.make(json!({ "image": picture(200, 40, [10, 20, 30]) })).await;
    let last = r.backend.last.lock().unwrap().clone().unwrap();
    let ff = last.first_frame.expect("the engine got the picture");
    assert_eq!(ff.len(), 64 * 32 * 3);
    assert!(ff.chunks_exact(3).all(|p| p == [10, 20, 30]));
    let g = r.getj("/videogen/gallery").await;
    assert_eq!(g["items"][0]["from_picture"], true, "{g}");
    assert!(!g.to_string().contains("data:image"), "the picture is not stored in the list");
    // without a picture the recipe says so too
    r.make(json!({})).await;
    let g = r.getj("/videogen/gallery").await;
    assert_eq!(g["items"][0]["from_picture"], false, "{g}");
    assert!(r.backend.last.lock().unwrap().clone().unwrap().first_frame.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_picture_that_cannot_be_used_is_refused_and_nothing_starts() {
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let cut = picture(8, 8, [1, 2, 3]);
    for image in [json!("https://example.org/a.png"), json!("data:image/gif;base64,R0lGODlhAQABAAAAACw="), json!("data:image/png;base64,!!!!"), json!(&cut[..60]), json!({ "a": 1 })] {
        let (s, b) = r.post("/videogen/generate", &req(json!({ "image": image }))).await;
        assert_eq!((s, code(&b).as_str()), (400, "err_vid_image"), "{image}: {b}");
    }
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    assert_eq!(r.getj("/videogen/job").await["state"], "idle");
}

/// Fails with `=4` (the channels of the latent are read with the wrong stride).
#[test]
fn the_encoded_picture_lands_on_latent_frame_zero_channel_by_channel() {
    let d = LatentDims { c: 3, f: 2, h: 2, w: 2 };
    // two encoded frames, so that a wrong stride is seen: value = channel * 100 + frame * 10 + index
    let data: Vec<f32> = (0..3).flat_map(|c| (0..2).flat_map(move |t| (0..4).map(move |i| (c * 100 + t * 10 + i) as f32))).collect();
    let out = first_frame_latent(&Latents { z: 3, t: 2, h: 2, w: 2, data }, d).unwrap();
    assert_eq!(out.len(), d.len());
    for c in 0..3 {
        for i in 0..4 {
            assert_eq!(out[d.index(c, 0, 0, 0) + i], (c * 100 + i) as f32);
            assert_eq!(out[d.index(c, 1, 0, 0) + i], 0.0);
        }
    }
    assert!(first_frame_latent(&Latents { z: 2, t: 1, h: 2, w: 2, data: vec![0.0; 8] }, d).is_err());
    assert!(first_frame_latent(&Latents { z: 3, t: 1, h: 2, w: 2, data: vec![0.0; 5] }, d).is_err());
}

impl Rig {
    async fn v1(&self, method: reqwest::Method, path: &str, key: Option<&str>, body: Option<&Value>) -> (u16, Vec<u8>) {
        let mut q = client().request(method, format!("http://127.0.0.1:{}/v1{path}", self.port));
        if let Some(k) = key {
            q = q.header("Authorization", format!("Bearer {k}"));
        }
        if let Some(b) = body {
            q = q.json(b);
        }
        let r = q.send().await.unwrap();
        (r.status().as_u16(), r.bytes().await.unwrap().to_vec())
    }
    async fn v1j(&self, method: reqwest::Method, path: &str, body: Option<&Value>) -> (u16, Value) {
        let (s, b) = self.v1(method, path, Some(KEY), body).await;
        (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
    }
    async fn v1_wait(&self, id: &str) -> Value {
        let t0 = Instant::now();
        loop {
            let (s, v) = self.v1j(reqwest::Method::GET, &format!("/videos/{id}"), None).await;
            assert_eq!(s, 200, "{v}");
            if v["status"] != "in_progress" {
                return v;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "{v}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

fn v1_req(extra: Value) -> Value {
    let mut b = json!({ "model": "test-vid", "prompt": "a small red house", "steps": 2, "size": "64x32", "seed": 3 });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

/// Fails with `=7` (any id is answered).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v1_needs_the_key_and_the_notice_and_runs_create_status_content_delete() {
    use reqwest::Method as M;
    let r = rig(0).await;
    r.install(tiny());
    let body = v1_req(json!({ "input_reference": { "image_url": picture(64, 32, [9, 8, 7]) } }));
    for key in [None, Some("wrong")] {
        assert_eq!(r.v1(M::POST, "/videos", key, Some(&body)).await.0, 401);
        assert_eq!(r.v1(M::GET, "/videos/video_x", key, None).await.0, 401);
        assert_eq!(r.v1(M::GET, "/videos/video_x/content", key, None).await.0, 401);
        assert_eq!(r.v1(M::DELETE, "/videos/video_x", key, None).await.0, 401);
    }
    let (s, v) = r.v1j(M::POST, "/videos", Some(&body)).await;
    assert_eq!(s, 403, "the notice was not read: {v}");
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    r.notice().await;
    let (s, v) = r.v1j(M::POST, "/videos", Some(&body)).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!((v["object"].as_str(), v["model"].as_str(), v["size"].as_str(), v["seconds"].as_str(), v["seed"].as_u64()), (Some("video"), Some("test-vid"), Some("64x32"), Some("1.125"), Some(3)));
    let id = v["id"].as_str().unwrap().to_string();
    assert!(id.starts_with("video_") && id.len() > 12, "{id}");
    let done = r.v1_wait(&id).await;
    assert_eq!((done["status"].as_str(), done["progress"].as_u64()), (Some("completed"), Some(100)), "{done}");
    assert!(done["completed_at"].as_u64().unwrap() >= done["created_at"].as_u64().unwrap());
    let (s, bytes) = r.v1(M::GET, &format!("/videos/{id}/content"), Some(KEY), None).await;
    assert_eq!(s, 200);
    assert_eq!(&bytes[..4], b"BVFR");
    assert_eq!(&bytes[20..23], &[9, 8, 7], "the fake keeps the picture as its first frame");
    assert_eq!(r.v1(M::GET, &format!("/videos/{id}/content?variant=thumbnail"), Some(KEY), None).await.0, 400);
    for p in ["/videos/video_0000000000000000", "/videos/video_0000000000000000/content"] {
        assert_eq!(r.v1(M::GET, p, Some(KEY), None).await.0, 404, "{p}");
    }
    let (s, v) = r.v1j(M::DELETE, &format!("/videos/{id}"), None).await;
    assert_eq!((s, v["deleted"].as_bool()), (200, Some(true)), "{v}");
    assert_eq!(r.v1(M::GET, &format!("/videos/{id}"), Some(KEY), None).await.0, 404);
    assert_eq!(r.v1(M::GET, &format!("/videos/{id}/content"), Some(KEY), None).await.0, 404);
}

/// Fails with `=5` (unknown fields accepted) and `=8` (a length above the maximum is cut).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v1_refuses_what_it_does_not_implement_and_turns_seconds_into_frames() {
    use reqwest::Method as M;
    let r = rig(0).await;
    r.install(tiny());
    r.notice().await;
    let cases = [
        json!({ "n": 1 }),
        json!({ "remix_id": "x" }),
        json!({ "image": "data:image/png;base64,AAAA" }),
        json!({ "input_reference": { "file_id": "f" } }),
        json!({ "input_reference": { "image_url": "https://example.org/a.png" } }),
        json!({ "input_reference": "x" }),
        json!({ "seconds": "4" }),
        json!({ "seconds": 0 }),
        json!({ "seconds": "soon" }),
        json!({ "seconds": 1, "frames": 9 }),
        json!({ "size": "128x128" }),
        json!({ "model": "sora-2" }),
        json!({ "prompt": "" }),
    ];
    for c in cases {
        let (s, v) = r.v1j(M::POST, "/videos", Some(&v1_req(c.clone()))).await;
        assert!(s == 400 || s == 404, "{c}: {s} {v}");
        assert!(v["error"]["message"].as_str().is_some_and(|m| !m.is_empty()), "{c}: {v}");
    }
    let multipart = client().post(format!("http://127.0.0.1:{}/v1/videos", r.port)).header("Authorization", format!("Bearer {KEY}")).header("Content-Type", "multipart/form-data; boundary=x").body("--x--").send().await.unwrap();
    assert_eq!(multipart.status().as_u16(), 415);
    assert_eq!(r.backend.calls.load(Ordering::SeqCst), 0);
    // 1 s at 8 frames per second = 8 frames, snapped to 4k+1 = 9; a very short clip still has one latent step
    for (sec, frames) in [(json!("1"), 9), (json!(2), 17), (json!(0.1), 5)] {
        let (s, v) = r.v1j(M::POST, "/videos", Some(&v1_req(json!({ "seconds": sec })))).await;
        assert_eq!(s, 200, "{v}");
        r.v1_wait(v["id"].as_str().unwrap()).await;
        assert_eq!(r.backend.last.lock().unwrap().clone().unwrap().frames, frames);
    }
}

/// Fails with `=10` (DELETE does not stop the job).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v1_delete_stops_a_running_job_and_the_next_one_can_start() {
    use reqwest::Method as M;
    let r = rig(300).await;
    r.install(tiny());
    r.notice().await;
    let (s, v) = r.v1j(M::POST, "/videos", Some(&v1_req(json!({ "steps": 6 })))).await;
    assert_eq!(s, 200, "{v}");
    let id = v["id"].as_str().unwrap().to_string();
    let (s, b) = r.v1j(M::POST, "/videos", Some(&v1_req(json!({})))).await;
    assert_eq!(s, 409, "one job at a time: {b}");
    assert_eq!(r.v1(M::GET, &format!("/videos/{id}/content"), Some(KEY), None).await.0, 409);
    let (s, v) = r.v1j(M::DELETE, &format!("/videos/{id}"), None).await;
    assert_eq!(s, 200, "{v}");
    assert_eq!(r.v1(M::GET, &format!("/videos/{id}"), Some(KEY), None).await.0, 404);
    let st = r.wait_state(&["stopped", "done"], 20).await;
    assert_eq!(st["state"], "stopped", "{st}");
}
