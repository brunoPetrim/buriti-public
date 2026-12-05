//! Whole-folder downloads (MLX) against a local mock server with tiny files: success, the atomic appearance of the folder, a
//! wrong hash, resume with `Range`, cancelling, the validation before anything is written and the free-space check.
//! Nothing goes to the internet (the URLs are the mock's, the `BURITI_HF_BASE` style of `hf_tests.rs`).

use std::collections::{HashMap, HashSet};

use axum::{
    body::{Body, Bytes},
    extract::{Path as AxPath, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};

use super::*;

fn hex_of(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

fn blob(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .collect()
}

#[derive(Clone, Default)]
struct M {
    files: Arc<HashMap<String, Vec<u8>>>,
    log: Arc<Mutex<Vec<(String, Option<String>)>>>,
    /// answer this file once with only the first N bytes, then break the connection
    cut: Arc<Mutex<HashMap<String, usize>>>,
    /// requests for these names wait until they are removed
    hold: Arc<Mutex<HashSet<String>>>,
}

async fn serve(State(m): State<M>, AxPath(name): AxPath<String>, headers: HeaderMap) -> Response {
    let range = headers.get("range").and_then(|v| v.to_str().ok()).map(str::to_string);
    m.log.lock().unwrap().push((name.clone(), range.clone()));
    while m.hold.lock().unwrap().contains(&name) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let Some(data) = m.files.get(&name) else { return StatusCode::NOT_FOUND.into_response() };
    if name == "slow" {
        let s = futures_util::stream::unfold(0u32, |i| async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Some((Ok::<Bytes, std::io::Error>(Bytes::from(vec![1u8; 200])), i + 1))
        });
        return Body::from_stream(s).into_response();
    }
    let start = range.and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok()).unwrap_or(0);
    if start > data.len() {
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }
    let body = &data[start..];
    let status = if start > 0 { StatusCode::PARTIAL_CONTENT } else { StatusCode::OK };
    let body: Body = match m.cut.lock().unwrap().remove(&name) {
        Some(n) => {
            let first = Bytes::copy_from_slice(&body[..n.min(body.len())]);
            let s = futures_util::stream::unfold(0u8, move |step| {
                let first = first.clone();
                async move {
                    match step {
                        0 => Some((Ok::<Bytes, std::io::Error>(first), 1)),
                        1 => {
                            tokio::time::sleep(Duration::from_millis(300)).await;
                            Some((Err(std::io::Error::other("cut")), 2))
                        }
                        _ => None,
                    }
                }
            });
            Body::from_stream(s)
        }
        None => Body::from(body.to_vec()),
    };
    let mut r = Response::builder().status(status);
    if start > 0 {
        r = r.header("Content-Range", format!("bytes {start}-{}/{}", data.len() - 1, data.len()));
    }
    r.body(body).unwrap()
}

async fn mock(files: Vec<(&str, Vec<u8>)>) -> (M, u16) {
    let m = M { files: Arc::new(files.into_iter().map(|(n, d)| (n.to_string(), d)).collect()), ..Default::default() };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = Router::new().route("/f/{name}", get(serve)).with_state(m.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (m, port)
}

fn home(tag: &str) -> Paths {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-mlxdl-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn downloads() -> Arc<Downloads> {
    let d = Downloads::new();
    d.set_hf_client(reqwest::Client::builder().no_proxy().build().unwrap());
    d
}

async fn finished(d: &Arc<Downloads>, id: &str) -> Progress {
    for _ in 0..600 {
        if let Some(p) = d.list().into_iter().find(|p| p.id == id && p.state != "running") {
            return p;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("download {id} did not finish");
}

fn spec(port: u16, name: &str, data: &[u8]) -> PartSpec {
    PartSpec { url: format!("http://127.0.0.1:{port}/f/{name}"), name: name.into(), size: data.len() as u64, sha256: hex_of(data) }
}

struct Set {
    config: Vec<u8>,
    weights: Vec<u8>,
    tok: Vec<u8>,
}

fn set() -> Set {
    Set { config: br#"{"model_type":"qwen2"}"#.to_vec(), weights: blob(1, 90_000), tok: blob(2, 5_000) }
}

fn files_of(p: u16, s: &Set) -> Vec<PartSpec> {
    vec![spec(p, "config.json", &s.config), spec(p, "model.safetensors", &s.weights), spec(p, "tokenizer.json", &s.tok)]
}

async fn serve_set(s: &Set) -> (M, u16) {
    mock(vec![("config.json", s.config.clone()), ("model.safetensors", s.weights.clone()), ("tokenizer.json", s.tok.clone())]).await
}

fn mlx_root(p: &Paths) -> PathBuf {
    p.models.join("mlx")
}

fn listing(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).map(|r| r.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    v.sort();
    v
}

#[tokio::test]
async fn the_folder_is_installed_and_nothing_else_is_left() {
    let s = set();
    let (_m, port) = serve_set(&s).await;
    let (p, d) = (home("ok"), downloads());
    d.start_folder(p.clone(), "mlx:tiny".into(), "tiny".into(), files_of(port, &s)).unwrap();
    let r = finished(&d, "mlx:tiny").await;
    assert_eq!((r.state, r.kind), ("done", "mlx"), "{:?}", r.message);
    assert_eq!(r.total, (s.config.len() + s.weights.len() + s.tok.len()) as u64);
    assert_eq!(r.done, r.total);
    let dir = mlx_root(&p).join("tiny");
    assert_eq!(listing(&dir), ["config.json", "model.safetensors", "tokenizer.json"]);
    assert_eq!(std::fs::read(dir.join("model.safetensors")).unwrap(), s.weights);
    assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), s.config);
    assert_eq!(listing(&mlx_root(&p)), ["tiny"], "no partdir and no .part left behind");
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn the_folder_appears_only_when_every_file_is_verified() {
    let s = set();
    let (m, port) = serve_set(&s).await;
    m.hold.lock().unwrap().insert("tokenizer.json".into());
    let (p, d) = (home("atomic"), downloads());
    d.start_folder(p.clone(), "mlx:a".into(), "a".into(), files_of(port, &s)).unwrap();
    // wait until the first two files are complete on the disk (in the partdir), the last one is held by the server
    let part = mlx_root(&p).join("a.partdir");
    for _ in 0..300 {
        if std::fs::metadata(part.join("model.safetensors.part")).map(|m| m.len() == s.weights.len() as u64).unwrap_or(false) && m.log.lock().unwrap().iter().any(|(n, _)| n == "tokenizer.json") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(part.is_dir());
    assert!(!mlx_root(&p).join("a").exists(), "the folder must not exist before the last file is verified");
    assert!(d.list().iter().any(|x| x.id == "mlx:a" && x.state == "running"));
    m.hold.lock().unwrap().clear();
    let r = finished(&d, "mlx:a").await;
    assert_eq!(r.state, "done", "{:?}", r.message);
    assert!(mlx_root(&p).join("a").join("config.json").is_file());
    assert!(!part.exists());
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn a_wrong_hash_deletes_that_file_and_installs_nothing() {
    let s = set();
    let (_m, port) = serve_set(&s).await;
    let mut files = files_of(port, &s);
    files[1].sha256 = hex_of(b"something else"); // the weights
    let (p, d) = (home("sha"), downloads());
    d.start_folder(p.clone(), "mlx:bad".into(), "bad".into(), files).unwrap();
    let r = finished(&d, "mlx:bad").await;
    assert_eq!(r.state, "error");
    assert_eq!(crate::errcode::code_of(r.message.as_deref().unwrap()).as_deref(), Some("err_sha"));
    let part = mlx_root(&p).join("bad.partdir");
    assert!(!part.join("model.safetensors.part").exists(), "the file with a wrong hash is deleted");
    assert!(part.join("config.json.part").exists(), "the verified files stay for the next try");
    assert!(!mlx_root(&p).join("bad").exists());
    // the rest of the folder is never completed with the bad file
    assert!(!part.join("model.safetensors").exists());
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn an_interrupted_download_resumes_with_range() {
    let s = set();
    let (m, port) = serve_set(&s).await;
    m.cut.lock().unwrap().insert("model.safetensors".into(), 30_000);
    let (p, d) = (home("resume"), downloads());
    d.start_folder(p.clone(), "mlx:r".into(), "r".into(), files_of(port, &s)).unwrap();
    let r = finished(&d, "mlx:r").await;
    assert_eq!(r.state, "error", "{:?}", r.message);
    let part = mlx_root(&p).join("r.partdir").join("model.safetensors.part");
    assert_eq!(std::fs::metadata(&part).unwrap().len(), 30_000, "what arrived is kept");
    assert!(!mlx_root(&p).join("r").exists());
    // the same call again continues
    d.start_folder(p.clone(), "mlx:r".into(), "r".into(), files_of(port, &s)).unwrap();
    let r = finished(&d, "mlx:r").await;
    assert_eq!(r.state, "done", "{:?}", r.message);
    assert!(m.log.lock().unwrap().iter().any(|(n, rg)| n == "model.safetensors" && rg.as_deref() == Some("bytes=30000-")), "{:?}", m.log.lock().unwrap());
    assert_eq!(std::fs::read(mlx_root(&p).join("r").join("model.safetensors")).unwrap(), s.weights);
    // the already complete first file was not downloaded again by the second run (it was verified from the disk)
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn cancelling_deletes_the_partdir() {
    let s = set();
    let (_m, port) = mock(vec![("config.json", s.config.clone()), ("slow", vec![0u8; 8])]).await;
    let files = vec![spec(port, "config.json", &s.config), PartSpec { url: format!("http://127.0.0.1:{port}/f/slow"), name: "model.safetensors".into(), size: 10_000_000, sha256: hex_of(b"x") }];
    let (p, d) = (home("cancel"), downloads());
    d.start_folder(p.clone(), "mlx:c".into(), "c".into(), files).unwrap();
    let part = mlx_root(&p).join("c.partdir");
    for _ in 0..300 {
        if part.join("model.safetensors.part").exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(part.join("model.safetensors.part").exists());
    d.cancel("mlx:c");
    let r = finished(&d, "mlx:c").await;
    assert_eq!(crate::errcode::code_of(r.message.as_deref().unwrap()).as_deref(), Some("err_cancelled"));
    assert!(!part.exists(), "cancel deletes the whole partdir");
    assert!(!mlx_root(&p).join("c").exists());
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn bad_plans_are_refused_before_anything_is_written() {
    let s = set();
    let (_m, port) = serve_set(&s).await;
    let (p, d) = (home("plan"), downloads());
    let good = files_of(port, &s);
    let code = |r: Result<(), String>| crate::errcode::code_of(&r.unwrap_err());
    let long = "a".repeat(101);
    for folder in ["", ".", "..", "a/b", "a\\b", "../x", "x..y", "x.partdir", "X.PARTDIR", "a b", "é", long.as_str()] {
        assert_eq!(code(d.start_folder(p.clone(), "j".into(), folder.into(), good.clone())).as_deref(), Some("err_dl_plan"), "folder {folder:?}");
    }
    let with = |f: &dyn Fn(&mut Vec<PartSpec>)| {
        let mut v = good.clone();
        f(&mut v);
        v
    };
    let bad: Vec<(&str, Vec<PartSpec>)> = vec![
        ("empty", vec![]),
        ("dir in name", with(&|v| v[0].name = "sub/config.json".into())),
        ("backslash", with(&|v| v[0].name = "..\\config.json".into())),
        ("dotdot", with(&|v| v[0].name = "a..b".into())),
        ("stream", with(&|v| v[0].name = "config.json:evil".into())),
        ("hidden", with(&|v| v[0].name = ".config".into())),
        ("part name", with(&|v| v[0].name = "x.part".into())),
        ("empty name", with(&|v| v[0].name = String::new())),
        ("duplicate", with(&|v| v[1].name = "CONFIG.json".into())),
        ("short hash", with(&|v| v[0].sha256 = "abc".into())),
        ("non hex hash", with(&|v| v[0].sha256 = "z".repeat(64))),
        ("zero size", with(&|v| v[0].size = 0)),
        ("no url", with(&|v| v[0].url = String::new())),
    ];
    for (what, files) in bad {
        assert_eq!(code(d.start_folder(p.clone(), "j".into(), "ok".into(), files)).as_deref(), Some("err_dl_plan"), "{what}");
    }
    assert!(!mlx_root(&p).join("ok.partdir").exists() && listing(&mlx_root(&p)).is_empty(), "nothing was written");
    assert!(d.list().is_empty());
    // an installed folder is not overwritten
    std::fs::create_dir_all(mlx_root(&p).join("ok")).unwrap();
    assert_eq!(code(d.start_folder(p.clone(), "j".into(), "ok".into(), good.clone())).as_deref(), Some("err_dl_plan"));
    // a job that is running cannot be started twice
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn the_free_space_is_checked_for_what_is_missing() {
    let s = set();
    let (_m, port) = serve_set(&s).await;
    let (p, d) = (home("space"), downloads());
    let total: u64 = (s.config.len() + s.weights.len() + s.tok.len()) as u64;
    let need = total + quantize_job::margin(total);
    d.set_free_space_fn(Arc::new(move |_| Some(need - 1)));
    let e = d.start_folder(p.clone(), "mlx:s".into(), "s".into(), files_of(port, &s)).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_quant_no_space"));
    assert!(d.list().is_empty() && !mlx_root(&p).join("s.partdir").exists());
    d.set_free_space_fn(Arc::new(move |_| Some(need)));
    d.start_folder(p.clone(), "mlx:s".into(), "s".into(), files_of(port, &s)).unwrap();
    assert_eq!(finished(&d, "mlx:s").await.state, "done");
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn the_same_job_cannot_run_twice() {
    let s = set();
    let (m, port) = serve_set(&s).await;
    m.hold.lock().unwrap().insert("config.json".into());
    let (p, d) = (home("twice"), downloads());
    d.start_folder(p.clone(), "mlx:t".into(), "t".into(), files_of(port, &s)).unwrap();
    let e = d.start_folder(p.clone(), "mlx:t".into(), "t".into(), files_of(port, &s)).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_in_progress"));
    m.hold.lock().unwrap().clear();
    assert_eq!(finished(&d, "mlx:t").await.state, "done");
    let _ = std::fs::remove_dir_all(&p.home);
}

#[test]
fn plain_ids() {
    for ok in ["a", "qwen3-0.6b-4bit", "A_b.c-9"] {
        assert!(plain_folder_id(ok), "{ok}");
    }
    for no in ["", ".", "..", "a/b", "a..b", "x.partdir", "a b", "a\0", "mlx/a"] {
        assert!(!plain_folder_id(no), "{no:?}");
    }
}
