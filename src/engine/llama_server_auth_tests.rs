//! NET-02 / SUP-01 in `LlamaServerEngine`: the command line carries `--api-key` as its last option and a random port, and every request the
//! engine makes to the child carries the key. Plants (`BURITI_PLANT_A39_ENG`): 4 the start leaves `--api-key` out
//! (`the_command_line_ends_with_the_key`), 1 the header is left out (`the_engine_requests_carry_the_key`).

use super::*;
use crate::engine::child_auth::{child_auth_tests::fake_child, child_auth_tests::KEY};

fn strs(a: &[std::ffi::OsString]) -> Vec<String> {
    a.iter().map(|s| s.to_string_lossy().into_owned()).collect()
}

fn engine(tag: &str) -> (LlamaServerEngine, std::path::PathBuf) {
    let home = std::env::temp_dir().join(format!("buriti-llama-auth-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let paths = Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home: home.clone() };
    (LlamaServerEngine::new(paths, 1), home)
}

#[test]
fn the_command_line_ends_with_the_key() {
    let model = std::path::Path::new("m.gguf");
    let mut s = Settings { ctx_size: 4096, gpu_layers: 0, threads: 0, ..Settings::default() };
    s.llama_opts = crate::llama_opts::LlamaOpts { flash_attn: "on".into(), ..Default::default() };
    let a = strs(&command_args_keyed(&s, 41234, "sekret", model, 1, Vec::new(), Vec::new()));
    assert_eq!(&a[a.len() - 2..], ["--api-key", "sekret"], "{a:?}"); // 4: the key is missing
    let at = a.iter().position(|x| x == "--port").unwrap();
    assert_eq!(a[at + 1], "41234", "the port that was chosen, not the one of the settings");
    assert!(!a.iter().any(|x| x == "8081"), "{a:?}");
    assert_eq!(a.iter().filter(|x| *x == "--api-key").count(), 1, "one key, and the options of the settings page cannot replace it");
}

#[tokio::test]
async fn the_engine_requests_carry_the_key() {
    let (port, seen) = fake_child().await;
    let (e, home) = engine("carry");
    e.port.store(port, Ordering::Relaxed);
    *e.secret.lock().unwrap() = KEY.to_string();
    assert_eq!(e.child_endpoint(), Some((port, KEY.to_string())));
    // `/props` (the audio marker) and a streamed POST (the chat route)
    assert_eq!(e.media_marker().await.expect("the marker request carries the key"), "<__media__>");
    let mut stream = e.post_stream("/v1/chat/completions", json!({ "messages": [] })).await.expect("the chat request carries the key");
    let mut raw = Vec::new();
    while let Some(chunk) = stream.next().await {
        raw.extend_from_slice(&chunk.unwrap());
    }
    assert!(String::from_utf8_lossy(&raw).contains("[DONE]"));
    assert!(seen.lock().unwrap().iter().all(|(_, ok)| *ok), "{:?}", seen.lock().unwrap());
    // a wrong key is refused by the child: the client reports it, nothing is retried without a key
    *e.secret.lock().unwrap() = "not-the-key".to_string();
    let err = e.post_stream("/v1/chat/completions", json!({})).await.err().expect("refused");
    assert!(err.contains("401"), "{err}");
    assert!(e.media_marker().await.is_err());
    let _ = std::fs::remove_dir_all(&home);
}
