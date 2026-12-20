//! The glue of the one retry without the projector (item 107): `start()` and `status()` of the llama.cpp engine with a real child process.
//! The child is this test executable itself: libtest refuses the `--host` argument and exits at once, which is exactly "the process died
//! before it was ever ready". No llama-server is run. Plants: `BURITI_PLANT_A26_MMPROJ=1..5` (6 is in the fall back tests).

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::*;
use crate::engine::mmproj_retry::{note, TEST_SERIAL};

/// A metadata-only GGUF; `vision` adds `clip.has_vision_encoder = true`.
fn gguf(vision: bool) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&u64::from(vision).to_le_bytes());
    if vision {
        let key = "clip.has_vision_encoder";
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&7u32.to_le_bytes()); // bool
        out.push(1);
    }
    out
}

fn rig(tag: &str) -> (LlamaServerEngine, Settings, std::path::PathBuf) {
    let home = std::env::temp_dir().join(format!("buriti-mmproj-glue-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let paths = Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home: home.clone() };
    let model = home.join("m.gguf");
    std::fs::write(&model, gguf(false)).unwrap();
    std::fs::write(home.join("m.mmproj.gguf"), gguf(true)).unwrap();
    let port = std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).expect("a free port").port(); // a free one, released at once
    let e = LlamaServerEngine::new(paths, port);
    *e.test_bin.lock().unwrap() = Some(std::env::current_exe().expect("the test executable"));
    let s = Settings { model_path: model.to_string_lossy().into_owned(), engine_port: port, ..Settings::default() };
    (e, s, home)
}

/// Polls `status()` until `done` says so; fails after 60 s.
async fn poll(e: &LlamaServerEngine, what: &str, done: impl Fn(&LlamaServerEngine, &EngineStatus) -> bool) -> EngineStatus {
    for _ in 0..1200 {
        let st = e.status().await;
        if done(e, &st) {
            return st;
        }
        assert_ne!(st.state, "stopped", "{what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out: {what}");
}

/// Fails with plants 1 (no retry), 2 (no note), 3 (note left on) and 4 (the flag stays for the next start).
#[tokio::test]
async fn a_child_that_dies_with_its_projector_is_started_once_more_without_it() {
    let _g = TEST_SERIAL.lock().await;
    let (e, s, home) = rig("retry");
    e.start(&s).await.expect("start");
    assert!(e.had_projector.load(Ordering::SeqCst) && e.vision().is_some(), "the first start takes the projector");
    assert!(note().is_none());
    // the first exit: the status that sees it starts again
    let st = poll(&e, "the retry", |e, st| e.retried.load(Ordering::SeqCst) || st.state == "error").await;
    assert_eq!(st.state, "starting", "{:?}", st.message);
    assert!(!e.had_projector.load(Ordering::SeqCst) && e.vision().is_none() && e.audio().is_none(), "the retry leaves the projector out");
    assert!(note().is_some(), "the user is told");
    assert!(!e.skip_mmproj.load(Ordering::SeqCst), "the flag is used up");
    // the retry exits too: a plain error, no third start, no note
    let st = poll(&e, "the end of the retry", |_, st| st.state == "error").await;
    assert!(st.message.is_some());
    assert!(note().is_none(), "nothing runs, so no note");
    assert_eq!(e.status().await.state, "error");
    // a start asked by the user takes the projector again
    e.start(&s).await.expect("start again");
    assert!(e.had_projector.load(Ordering::SeqCst), "the next start keeps the projector");
    e.stop().await;
    let _ = std::fs::remove_dir_all(&home);
}

/// A process that had answered before and then died is not retried. Fails with plant 5.
#[tokio::test]
async fn a_child_that_was_ready_and_died_later_is_not_retried() {
    let _g = TEST_SERIAL.lock().await;
    let (e, s, home) = rig("ready");
    e.start(&s).await.expect("start");
    e.ever_ready.store(true, Ordering::SeqCst);
    let st = poll(&e, "the exit", |e, st| e.retried.load(Ordering::SeqCst) || st.state == "error").await;
    assert_eq!(st.state, "error");
    assert!(note().is_none());
    e.stop().await;
    let _ = std::fs::remove_dir_all(&home);
}
