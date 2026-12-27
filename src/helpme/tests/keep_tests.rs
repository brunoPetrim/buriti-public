//! The report that survives (`saved.rs`), the answers of the person (`eyes.rs`) through the real routes, and the size of the report. Fake engine.
//! Plants: `BURITI_PLANT_A68_SAVED` 1 to 3, `BURITI_PLANT_A68_EYES` 1 to 3.

use super::*;
use crate::helpme::{eyes, job, saved};

fn on_disk(r: &Rig) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(saved::path(&r.dir)).ok()?).ok()
}

/// Waits for a report on disk that says the battery is running and has at least one result.
async fn running_copy(r: &Rig) -> Vec<u8> {
    let t0 = Instant::now();
    loop {
        if let Some(v) = on_disk(r) {
            let items = v["report"]["sections"].as_array().map_or(0, |a| a.iter().filter_map(|s| s["items"].as_array()).flatten().filter(|i| i["model"].is_string()).count());
            let state = v["state"].as_str().unwrap_or("").to_string();
            assert!(!["done", "failed"].contains(&state.as_str()), "the battery ended before a partial report was seen");
            if state == "running" && items > 0 {
                return serde_json::to_vec(&v).unwrap();
            }
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "no partial report on disk while the battery runs");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The program "crashes" in the middle: what was on disk at that moment is all the next start has. Fails with SAVED plants 1 and 2.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_battery_cut_by_a_crash_leaves_a_report_that_says_so() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    r.fake.token_ms.store(150, Ordering::SeqCst); // slow answers: the file is looked at in the middle
    assert_eq!(r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await.0, 200);
    let cut = running_copy(&r).await;
    r.post("/helpme/stop", json!({})).await;
    r.wait_state(&["stopped"], 60).await;
    // the state is known a moment before the file is written
    let t0 = Instant::now();
    while on_disk(&r).is_none_or(|v| v["state"] != "stopped") {
        assert!(t0.elapsed() < Duration::from_secs(20), "a stop leaves the final report on disk");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    std::fs::write(saved::path(&r.dir), &cut).unwrap();
    job::forget(r.port);
    let s = r.status().await;
    assert_eq!((s["state"].as_str(), s["can_stop"].as_bool()), (Some("interrupted"), Some(false)), "{s}");
    let (code, txt) = r.get("/helpme/report").await;
    assert_eq!(code, 200);
    assert!(txt.contains("INTERRUPTED: the program ended before the battery did, during \"") && txt.contains("PARTIAL report"), "{txt}");
    assert!(txt.contains("last lines of the log:") && txt.contains("-- model: tiny.gguf"), "{txt}");
    assert!(txt.contains("tiny.gguf") && !txt.contains(TOKEN) && !txt.contains(KEY));

    // an answer given after the restart, then a second restart: nothing is lost and the words are not repeated
    assert_eq!(r.post("/helpme/answer", json!({ "id": "dark", "value": "yes", "comment": "" })).await.0, 200);
    job::forget(r.port);
    let again = r.get("/helpme/report").await.1;
    assert_eq!(again.matches("INTERRUPTED:").count(), 1, "{again}");
    assert!(again.contains("Yes       | The dark theme"), "{again}");
    // a new battery can start
    assert_eq!(r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await.0, 200);
    r.post("/helpme/stop", json!({})).await;
    r.wait_state(&["stopped"], 60).await;
}

/// Fails with EYES plants 1, 2 and 3.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_answers_of_the_person_reach_the_report_and_survive() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    let answer = |id: &str, value: &str, comment: &str| json!({ "id": id, "value": value, "comment": comment });
    let (s, b) = r.post("/helpme/answer", answer("dark", "yes", "")).await;
    assert_eq!((s, b["code"].as_str()), (404, Some("err_hm_no_job")), "before any battery: {b}");
    assert_eq!(r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await.0, 200);
    let typed = "<b>bold</b> <img src=x onerror=alert(1)> | 100% & more";
    assert_eq!(r.post("/helpme/answer", answer("dark", "yes", typed)).await.0, 200, "accepted while it runs");
    let end = r.wait_state(&["done", "failed"], 120).await;
    assert_eq!(end["state"], "done");
    assert_eq!(r.post("/helpme/answer", answer("keyboard", "no", &format!("write to {} about it", mail()))).await.0, 200, "and after it");

    let (s, b) = r.post("/helpme/answer", answer("stop", "yes", &"x".repeat(eyes::COMMENT_MAX + 1))).await;
    assert_eq!((s, b["code"].as_str(), b["args"][0].as_str()), (400, Some("err_hm_comment"), Some("300")), "{b}");
    for bad in [answer("nothing", "yes", ""), answer("dark", "perhaps", ""), json!([])] {
        let (s, b) = r.post("/helpme/answer", bad).await;
        assert_eq!((s, b["code"].as_str()), (400, Some("err_hm_answer")), "{b}");
    }

    let check = |txt: &str, what: &str| {
        assert!(txt.contains(&format!("| {typed}")), "{what}: the comment is not as typed: {txt}");
        assert!(txt.contains("No        | Windows close with Esc"), "{what}: {txt}");
        assert!(!txt.contains("example.com"), "{what}: the privacy cleaning was skipped");
    };
    check(&r.get("/helpme/report").await.1, "after the battery");
    let js: Value = serde_json::from_str(&r.get("/helpme/report?format=json").await.1).unwrap();
    assert_eq!(js["person"].as_array().map(Vec::len), Some(2), "{js}");
    let st = r.status().await;
    assert_eq!((st["answers"].as_array().map(Vec::len), st["comment_max"].as_u64()), (Some(2), Some(300)));
    assert!(st["eyes"].as_array().unwrap().iter().any(|x| x == "dark"));
    // a restart, then a second battery
    job::forget(r.port);
    check(&r.get("/helpme/report").await.1, "after a restart");
    assert_eq!(r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await.0, 200);
    r.wait_state(&["done", "failed"], 120).await;
    check(&r.get("/helpme/report").await.1, "after a second battery");
}

/// The field `add` takes only the small models of `to_add`, and what the user had before is never deleted by the delete box.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn everything_adds_what_is_missing_and_deletes_only_its_own() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    let p: Value = serde_json::from_str(&r.get("/helpme/plan?lang=pt").await.1).unwrap();
    let kinds: Vec<String> = p["everything"]["add"].as_array().unwrap().iter().map(|a| a["id"].as_str().unwrap().split(':').next().unwrap().to_string()).collect();
    for k in ["whisper", "voice", "gguf"] {
        assert!(kinds.iter().any(|x| x == k), "{k} is missing in {kinds:?}");
    }
    assert!(p["everything"]["add"].as_array().unwrap().iter().all(|a| a["size_mb"].as_u64().unwrap() > 0));
    let (s, b) = r.post("/helpme/start", json!({ "models": ["tiny.gguf"], "add": ["gguf:gpt-oss-20b"] })).await;
    assert_eq!((s, b["code"].as_str()), (400, Some("err_hm_bad_model")), "{b}");
    let whisper = r.st.paths.whisper_models_dir().join(crate::whisper::models::MODELS[0].file);
    std::fs::create_dir_all(whisper.parent().unwrap()).unwrap();
    std::fs::write(&whisper, b"mine").unwrap();
    let id = format!("whisper:{}", crate::whisper::models::MODELS[0].id);
    assert_eq!(r.post("/helpme/start", json!({ "models": ["tiny.gguf"], "add": [id], "delete_after": true })).await.0, 200);
    assert_eq!(r.wait_state(&["done", "failed"], 120).await["state"], "done");
    assert!(whisper.is_file() && r.dir.join("models/tiny.gguf").is_file(), "a file the user had was deleted");
}

/// A whole run with three models, and the size an "everything" run would have: the report says how to send it when it is too long for an issue.
/// Fails with SAVED plant 3.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_report_too_long_for_an_issue_says_to_attach_the_file() {
    let r = rig().await;
    let names = ["one.gguf", "two.gguf", "three.gguf"];
    names.iter().for_each(|n| r.add_model(n));
    assert_eq!(r.post("/helpme/start", json!({ "models": names })).await.0, 200);
    r.wait_state(&["done", "failed"], 180).await;
    let txt = r.get("/helpme/report").await.1;
    let n = txt.chars().count();
    println!("a run with {} fake models: {n} characters", names.len());
    assert!(n < ISSUE_MAX_CHARS && !txt.contains("LONG REPORT"), "{n} characters");

    let mut big = Report::new();
    for (id, _) in SECTIONS {
        for i in 0..40 {
            big.section(id).items.push(Item { status: Status::Pass, name: format!("check {i}"), detail: "a result of the usual length, with a few numbers 12.3 and words ".repeat(2), group: Some("model.gguf".into()) });
        }
    }
    big.final_state = "done".into();
    let txt = render_txt(&big, &private(), false);
    assert!(txt.chars().count() > ISSUE_MAX_CHARS);
    assert!(txt.lines().nth(1).unwrap().starts_with("LONG REPORT: about ") && txt.contains("drag the downloaded .txt file"), "{}", &txt[..300]);
    assert!(txt.starts_with(BEGIN) && txt.trim_end().ends_with(END), "nothing is cut");
    assert!(fits_an_issue(60_000) && !fits_an_issue(ISSUE_MAX_CHARS - 10));
}
