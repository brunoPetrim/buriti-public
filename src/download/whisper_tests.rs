//! D122: the whisper.cpp package and model downloads against a local mock (GitHub release list, package, model).
//! Nothing is fetched from the internet and nothing extracted is run.

use super::*;
use axum::{extract::State, response::IntoResponse, routing::get, Router};
use serde_json::json;

fn hex_of(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn release(tag: &str, asset: &str, url: &str, digest: Option<&str>) -> serde_json::Value {
    let mut a = json!({ "name": asset, "browser_download_url": url });
    if let Some(d) = digest {
        a["digest"] = json!(format!("sha256:{d}"));
    }
    json!({ "tag_name": tag, "draft": false, "assets": [a] })
}

#[test]
fn the_newest_b_release_with_the_asset_and_a_digest_is_picked() {
    let h = |c: char| c.to_string().repeat(64);
    let rels = vec![
        json!({ "tag_name": "v1.9.0", "assets": [] }),                                              // version tag, no binaries
        release("b9000", "whisper-bin-x64.zip", "u-9000", None),                                    // newest, but no digest
        release("b8000", "whisper-bin-x64.zip", "u-8000", Some(&h('a'))),
        release("b100", "whisper-bin-x64.zip", "u-100", Some(&h('b'))),
        release("b9500", "whisper-bin-Win32.zip", "u-9500", Some(&h('c'))),                          // another asset
        release("v2.0.0", "whisper-bin-x64.zip", "u-v2", Some(&h('d'))),                             // not a bNNNN tag
        json!({ "tag_name": "b9900", "draft": true, "assets": [{ "name": "whisper-bin-x64.zip", "browser_download_url": "u-draft", "digest": format!("sha256:{}", h('e')) }] }),
        release("b7000", "whisper-bin-x64.zip", "u-7000", Some("short")),                           // malformed digest
    ];
    let (tag, url, sha) = pick_whisper_release(&rels, "whisper-bin-x64.zip").unwrap();
    assert_eq!((tag.as_str(), url.as_str(), sha), ("b8000", "u-8000", h('a')));
    assert!(pick_whisper_release(&rels, "whisper-bin-ubuntu-x64.tar.gz").is_none());
    assert_eq!(build_number("b1234"), Some(1234));
    assert_eq!((build_number("v1.9.0"), build_number("b"), build_number("bx1")), (None, None, None));
}

/// A package with the server binary one folder down (as the official zip has it), a decoy that tries to leave the folder
/// (zip only: the tar writer refuses such a name) and nothing that is ever run.
fn package(asset: &str, bin: &str, with_slip: bool) -> Vec<u8> {
    if asset.ends_with(".zip") {
        use std::io::Write;
        let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        z.start_file(format!("Release/{bin}"), opt).unwrap();
        z.write_all(b"not a program").unwrap();
        if with_slip {
            z.start_file("../escaped-whisper.txt", opt).unwrap();
            z.write_all(b"evil").unwrap();
        }
        z.finish().unwrap().into_inner()
    } else {
        let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut t = tar::Builder::new(gz);
        let data = b"not a program";
        let mut h = tar::Header::new_gnu();
        h.set_size(data.len() as u64);
        h.set_mode(0o755);
        h.set_cksum();
        t.append_data(&mut h, format!("whisper-bin/{bin}"), &data[..]).unwrap();
        t.into_inner().unwrap().finish().unwrap()
    }
}

struct Mock {
    port: u16,
}

#[derive(Clone)]
struct MockState {
    releases: Arc<Mutex<serde_json::Value>>,
    pkg: Arc<Vec<u8>>,
    model: Arc<Vec<u8>>,
}

async fn mock(pkg: Vec<u8>, model: Vec<u8>, make_releases: impl FnOnce(u16) -> serde_json::Value) -> (Mock, Arc<Mutex<serde_json::Value>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let releases = Arc::new(Mutex::new(make_releases(port)));
    let st = MockState { releases: releases.clone(), pkg: Arc::new(pkg), model: Arc::new(model) };
    let app = Router::new()
        .route("/releases", get(|State(s): State<MockState>| async move { axum::Json(s.releases.lock().unwrap().clone()).into_response() }))
        .route("/pkg", get(|State(s): State<MockState>| async move { (*s.pkg).clone().into_response() }))
        .route("/model", get(|State(s): State<MockState>| async move { (*s.model).clone().into_response() }))
        .with_state(st);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (Mock { port }, releases)
}

fn home(tag: &str) -> Paths {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-whdl-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

async fn finished(d: &Arc<Downloads>, id: &str) -> Progress {
    for _ in 0..200 {
        if let Some(p) = d.list().into_iter().find(|p| p.id == id && p.state != "running") {
            return p;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("download {id} did not finish");
}

fn code(p: &Progress) -> String {
    crate::errcode::code_of(p.message.as_deref().unwrap_or("")).unwrap_or_else(|| format!("no code: {:?}", p.message))
}

fn server_name() -> &'static str {
    if cfg!(windows) { "whisper-server.exe" } else { "whisper-server" }
}

#[tokio::test]
async fn the_package_is_checked_extracted_and_never_escapes_its_folder() {
    let Some(asset) = crate::whisper::this_asset() else { return };
    let pkg = package(asset, server_name(), true);
    let sha = hex_of(&pkg);
    let (m, _) = mock(pkg, vec![], |port| json!([release("v1.9.0", asset, "http://127.0.0.1:1/never", Some(&"0".repeat(64))), release("b500", asset, &format!("http://127.0.0.1:{port}/pkg"), Some(&sha))])).await;
    let paths = home("pkg");
    let d = Downloads::new();
    d.start_whisper_engine_from(paths.clone(), format!("http://127.0.0.1:{}/releases", m.port), format!("http://127.0.0.1:{}/", m.port)).unwrap();
    let p = finished(&d, WHISPER_ENGINE_ID).await;
    assert_eq!(p.state, "done", "{:?}", p.message);
    assert_eq!(p.kind, "whisper-engine");
    assert!(paths.whisper_binary().is_file(), "found one folder down");
    assert!(paths.whisper_binary().starts_with(paths.whisper_engine_dir()));
    // nothing left over, nothing outside
    assert!(!paths.home.join("whisper-engine.new").exists());
    assert!(std::fs::read_dir(&paths.home).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().ends_with(".part")));
    assert!(!paths.home.join("escaped-whisper.txt").exists() && !paths.home.parent().unwrap().join("escaped-whisper.txt").exists(), "zip-slip");
    // a second run replaces the package as a whole (the old folder's extra file is gone)
    std::fs::write(paths.whisper_engine_dir().join("stale.txt"), b"x").unwrap();
    d.start_whisper_engine_from(paths.clone(), format!("http://127.0.0.1:{}/releases", m.port), format!("http://127.0.0.1:{}/", m.port)).unwrap();
    assert_eq!(finished(&d, WHISPER_ENGINE_ID).await.state, "done");
    assert!(!paths.whisper_engine_dir().join("stale.txt").exists());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a_wrong_hash_a_foreign_url_or_no_release_keep_the_old_package_untouched() {
    let Some(asset) = crate::whisper::this_asset() else { return };
    let pkg = package(asset, server_name(), false);
    let good = hex_of(&pkg);
    let paths = home("bad");
    std::fs::create_dir_all(paths.whisper_engine_dir()).unwrap();
    std::fs::write(paths.whisper_engine_dir().join("keep.txt"), b"old").unwrap();
    let d = Downloads::new();
    let run = |releases: serde_json::Value, prefix_ok: bool| {
        let (d, paths, pkg) = (d.clone(), paths.clone(), pkg.clone());
        async move {
            let (m, _) = mock(pkg, vec![], |_| releases).await;
            let prefix = if prefix_ok { format!("http://127.0.0.1:{}/", m.port) } else { "https://github.com/ggml-org/whisper.cpp/".to_string() };
            d.start_whisper_engine_from(paths, format!("http://127.0.0.1:{}/releases", m.port), prefix).unwrap();
            finished(&d, WHISPER_ENGINE_ID).await
        }
    };
    // the digest says something else than the bytes
    let url = |port: u16| format!("http://127.0.0.1:{port}/pkg");
    // the port of the mock is only known once it runs: the list is filled in after
    let (m1, rel1) = mock(pkg.clone(), vec![], |_| json!([])).await;
    *rel1.lock().unwrap() = json!([release("b1", asset, &url(m1.port), Some(&"f".repeat(64)))]);
    d.start_whisper_engine_from(paths.clone(), format!("http://127.0.0.1:{}/releases", m1.port), format!("http://127.0.0.1:{}/", m1.port)).unwrap();
    let p = finished(&d, WHISPER_ENGINE_ID).await;
    assert_eq!((p.state, code(&p).as_str()), ("error", "err_sha"));
    assert!(paths.whisper_engine_dir().join("keep.txt").is_file(), "the old package stays");
    assert!(!paths.home.join("whisper-engine.new").exists());
    // the URL is not the expected origin
    let p = run(json!([release("b1", asset, "http://127.0.0.1:9/pkg", Some(&good))]), false).await;
    assert_eq!(code(&p), "err_bad_url");
    // no release with the asset and a digest
    let p = run(json!([release("b1", asset, "http://127.0.0.1:9/pkg", None), json!({ "tag_name": "v1.9.0", "assets": [] })]), true).await;
    assert_eq!(code(&p), "err_whisper_no_release");
    assert!(paths.whisper_engine_dir().join("keep.txt").is_file());
    // a package without the server inside is refused, not installed
    let empty = package(asset, "readme.txt", false);
    let (m2, rel2) = mock(empty.clone(), vec![], |_| json!([])).await;
    *rel2.lock().unwrap() = json!([release("b1", asset, &url(m2.port), Some(&hex_of(&empty)))]);
    d.start_whisper_engine_from(paths.clone(), format!("http://127.0.0.1:{}/releases", m2.port), format!("http://127.0.0.1:{}/", m2.port)).unwrap();
    assert_eq!(code(&finished(&d, WHISPER_ENGINE_ID).await), "err_whisper_no_server_pkg");
    assert!(paths.whisper_engine_dir().join("keep.txt").is_file());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a_model_is_kept_only_when_its_hash_matches() {
    let bytes: Vec<u8> = (0..70_000u32).map(|i| (i % 251) as u8).collect();
    let (m, _) = mock(vec![], bytes.clone(), |_| json!([])).await;
    let url = format!("http://127.0.0.1:{}/model", m.port);
    let paths = home("model");
    let d = Downloads::new();
    let model = &crate::whisper::models::MODELS[0];
    let id = format!("whisper:{}", model.id);
    // wrong hash: nothing stays, not even the .part
    d.start_whisper_model_from(paths.clone(), model, url.clone(), "0".repeat(64)).unwrap();
    let p = finished(&d, &id).await;
    assert_eq!((p.state, code(&p).as_str(), p.kind), ("error", "err_sha", "whisper-model"));
    let dir = paths.whisper_models_dir();
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "no file, no .part");
    // right hash: the file is there with the bytes, and the progress reached the end
    d.start_whisper_model_from(paths.clone(), model, url, hex_of(&bytes)).unwrap();
    let p = finished(&d, &id).await;
    assert_eq!(p.state, "done", "{:?}", p.message);
    assert_eq!(std::fs::read(dir.join(model.file)).unwrap(), bytes);
    assert_eq!((p.done, p.total), (bytes.len() as u64, bytes.len() as u64));
    assert!(!dir.join(format!("{}.part", model.file)).exists());
    let _ = std::fs::remove_dir_all(&paths.home);
}
