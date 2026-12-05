//! D131: downloads of several files (split GGUF, Hugging Face addresses) against a local mock server with tiny files:
//! one job, per-file hashes, resume, a wrong hash, a server that ignores `Range`, cancelling, the free-space check and the
//! rule that nothing is installed (final name) until every file is verified. Nothing goes to the internet.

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

/// Deterministic bytes that do not repeat in a way that hides a misplaced chunk.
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
    /// every request: (name, Range header)
    log: Arc<Mutex<Vec<(String, Option<String>)>>>,
    /// answer this file once with only the first N bytes, then break the connection
    cut: Arc<Mutex<HashMap<String, usize>>>,
    /// the server does not know `Range`
    ignore_range: Arc<AtomicBool>,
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
        // a file that arrives slowly forever (cancelling)
        let s = futures_util::stream::unfold(0u32, |i| async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Some((Ok::<Bytes, std::io::Error>(Bytes::from(vec![1u8; 200])), i + 1))
        });
        return Body::from_stream(s).into_response();
    }
    let start = if m.ignore_range.load(Ordering::Relaxed) { 0 } else { range.and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok()).unwrap_or(0) };
    if start > data.len() {
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }
    let body = &data[start..];
    let status = if start > 0 { StatusCode::PARTIAL_CONTENT } else { StatusCode::OK };
    let cut = m.cut.lock().unwrap().remove(&name);
    let body: Body = match cut {
        Some(n) => {
            // the first bytes, a pause so they reach the client, then a broken connection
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
    let dir = std::env::temp_dir().join(format!("buriti-parts-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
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

fn spec(port: u16, remote: &str, local: &str, data: &[u8]) -> PartSpec {
    PartSpec { url: format!("http://127.0.0.1:{port}/f/{remote}"), name: local.into(), size: data.len() as u64, sha256: hex_of(data) }
}

fn names(p: &Paths) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(&p.models).map(|r| r.flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
    v.sort();
    v
}

fn code_of(p: &Progress) -> String {
    crate::errcode::code_of(p.message.as_deref().unwrap_or("")).unwrap_or_else(|| format!("not coded: {:?}", p.message))
}

const SHARDS: [&str; 3] = ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"];

fn shard_data() -> Vec<Vec<u8>> {
    // the first shard is small (metadata only), as in a real split
    vec![blob(1, 700), blob(2, 90_000), blob(3, 120_001)]
}

async fn split_setup() -> (M, u16, Vec<Vec<u8>>, Vec<PartSpec>) {
    let data = shard_data();
    let (m, port) = mock(vec![("s1", data[0].clone()), ("s2", data[1].clone()), ("s3", data[2].clone()), ("slow", vec![0; 1])]).await;
    let specs: Vec<PartSpec> = (0..3).map(|i| spec(port, &format!("s{}", i + 1), SHARDS[i], &data[i])).collect();
    (m, port, data, specs)
}

#[tokio::test]
async fn three_parts_are_one_job_with_one_total_and_every_file_is_checked() {
    let (m, _port, data, specs) = split_setup().await;
    let p = home("three");
    let d = downloads();
    let total: u64 = data.iter().map(|x| x.len() as u64).sum();
    d.start_files(p.clone(), "split".into(), "model", specs, vec![("m-00001-of-00003.gguf.source.json".into(), "{\"source\":\"huggingface\"}".into())]).unwrap();
    // one progress entry, whose total is the sum of all the files from the start
    let first = d.list().into_iter().find(|x| x.id == "split").unwrap();
    assert_eq!((first.kind, first.total), ("model", total));
    let end = finished(&d, "split").await;
    assert_eq!(end.state, "done", "{:?}", end.message);
    assert_eq!(d.list().len(), 1, "one job, one bar");
    assert_eq!(end.done, total);
    assert_eq!(names(&p), ["m-00001-of-00003.gguf", "m-00001-of-00003.gguf.source.json", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"], "no .part left");
    for (i, s) in SHARDS.iter().enumerate() {
        assert_eq!(std::fs::read(p.models.join(s)).unwrap(), data[i], "{s}");
    }
    assert_eq!(m.log.lock().unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn nothing_has_its_final_name_until_every_file_is_verified() {
    let (m, _port, _data, specs) = split_setup().await;
    let p = home("gate");
    let d = downloads();
    m.hold.lock().unwrap().insert("s3".into()); // the last shard waits
    d.start_files(p.clone(), "gate".into(), "model", specs, vec![]).unwrap();
    // wait until the third file was asked for: the first two are complete by then
    for _ in 0..500 {
        if m.log.lock().unwrap().iter().any(|(n, _)| n == "s3") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    let during = names(&p);
    assert!(during.iter().all(|n| n.ends_with(".part")), "no model file may exist yet: {during:?}");
    assert!(during.contains(&"m-00001-of-00003.gguf.part".to_string()) && during.contains(&"m-00002-of-00003.gguf.part".to_string()), "{during:?}");
    assert_eq!(d.list()[0].detail.as_ref().unwrap()["part"], 3);
    m.hold.lock().unwrap().clear();
    assert_eq!(finished(&d, "gate").await.state, "done");
    assert_eq!(names(&p).len(), 3);
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn a_wrong_hash_fails_the_job_and_nothing_is_installed() {
    let (_m, _port, _data, mut specs) = split_setup().await;
    specs[1].sha256 = "0".repeat(64); // the second shard "has" another hash
    let p = home("badsha");
    let d = downloads();
    d.start_files(p.clone(), "bad".into(), "model", specs, vec![("note.source.json".into(), "x".into())]).unwrap();
    let end = finished(&d, "bad").await;
    assert_eq!(end.state, "error");
    assert_eq!(code_of(&end), "err_sha");
    let left = names(&p);
    // the corrupt file is gone, the good first one stays resumable, no model file, no note
    assert_eq!(left, ["m-00001-of-00003.gguf.part"], "{left:?}");
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn an_interrupted_download_resumes_and_does_not_repeat_finished_files() {
    let (m, _port, data, specs) = split_setup().await;
    let p = home("resume");
    let d = downloads();
    let half = data[1].len() / 2;
    m.cut.lock().unwrap().insert("s2".into(), half);
    d.start_files(p.clone(), "res".into(), "model", specs.clone(), vec![]).unwrap();
    let end = finished(&d, "res").await;
    assert_eq!(end.state, "error");
    assert_eq!(code_of(&end), "err_network", "{:?}", end.message);
    let left = names(&p);
    assert_eq!(left, ["m-00001-of-00003.gguf.part", "m-00002-of-00003.gguf.part"], "{left:?}");
    assert_eq!(std::fs::metadata(p.models.join("m-00002-of-00003.gguf.part")).unwrap().len(), half as u64);
    // try again: the first file is only hashed (no request), the second continues with Range, the third is new
    m.log.lock().unwrap().clear();
    d.start_files(p.clone(), "res".into(), "model", specs, vec![]).unwrap();
    let end = finished(&d, "res").await;
    assert_eq!(end.state, "done", "{:?}", end.message);
    let log = m.log.lock().unwrap().clone();
    assert!(!log.iter().any(|(n, _)| n == "s1"), "the finished file is not asked for again: {log:?}");
    assert!(log.iter().any(|(n, r)| n == "s2" && r.as_deref() == Some(&format!("bytes={half}-"))), "{log:?}");
    assert!(log.iter().any(|(n, r)| n == "s3" && r.is_none()), "{log:?}");
    for (i, s) in SHARDS.iter().enumerate() {
        assert_eq!(std::fs::read(p.models.join(s)).unwrap(), data[i], "{s}: the hash covers the part that was already there");
    }
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn a_server_that_ignores_range_makes_the_file_start_over() {
    let (m, _port, data, specs) = split_setup().await;
    let p = home("norange");
    std::fs::create_dir_all(&p.models).unwrap();
    std::fs::write(p.models.join("m-00002-of-00003.gguf.part"), &data[1][..1000]).unwrap();
    m.ignore_range.store(true, Ordering::Relaxed);
    let d = downloads();
    d.start_files(p.clone(), "nr".into(), "model", specs, vec![]).unwrap();
    let end = finished(&d, "nr").await;
    assert_eq!(end.state, "done", "{:?}", end.message);
    assert_eq!(std::fs::read(p.models.join("m-00002-of-00003.gguf")).unwrap(), data[1]);
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn a_leftover_that_is_not_a_prefix_of_the_file_is_caught_by_the_hash() {
    let (_m, _port, data, specs) = split_setup().await;
    let p = home("stale");
    std::fs::create_dir_all(&p.models).unwrap();
    let mut wrong = data[0].clone();
    wrong[3] ^= 0xFF; // same length as the file: looks complete, is not
    std::fs::write(p.models.join("m-00001-of-00003.gguf.part"), &wrong).unwrap();
    let d = downloads();
    d.start_files(p.clone(), "st".into(), "model", specs, vec![]).unwrap();
    let end = finished(&d, "st").await;
    assert_eq!((end.state, code_of(&end).as_str()), ("error", "err_sha"));
    assert!(names(&p).is_empty(), "the bad leftover is deleted: {:?}", names(&p));
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn a_file_bigger_than_announced_is_refused_and_discarded() {
    let (_m, port, data, mut specs) = split_setup().await;
    specs[0] = spec(port, "s1", SHARDS[0], &data[0]);
    specs[0].size -= 10; // the catalog says 10 bytes less than the server sends
    let p = home("big");
    let d = downloads();
    d.start_files(p.clone(), "big".into(), "model", specs, vec![]).unwrap();
    let end = finished(&d, "big").await;
    assert_eq!(code_of(&end), "err_dl_size");
    assert!(names(&p).is_empty(), "{:?}", names(&p));
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn the_free_space_of_the_total_is_checked_before_anything_is_written() {
    let (m, _port, data, specs) = split_setup().await;
    let p = home("space");
    let d = downloads();
    let total: u64 = data.iter().map(|x| x.len() as u64).sum();
    let need = total + quantize_job::margin(total);
    d.set_free_space_fn(Arc::new(move |_| Some(need - 1)));
    let e = d.start_files(p.clone(), "sp".into(), "model", specs.clone(), vec![]).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_quant_no_space"), "{e}");
    assert!(d.list().is_empty(), "no job was started");
    assert!(m.log.lock().unwrap().is_empty(), "no request was made");
    assert!(names(&p).is_empty());
    // exactly enough: starts; unknown free space: starts
    d.set_free_space_fn(Arc::new(move |_| Some(need)));
    d.start_files(p.clone(), "sp".into(), "model", specs.clone(), vec![]).unwrap();
    assert_eq!(finished(&d, "sp").await.state, "done");
    let p2 = home("space2");
    d.set_free_space_fn(Arc::new(|_| None));
    d.start_files(p2.clone(), "sp2".into(), "model", specs.clone(), vec![]).unwrap();
    assert_eq!(finished(&d, "sp2").await.state, "done");
    // what a leftover already holds needs no new space
    let p3 = home("space3");
    std::fs::create_dir_all(&p3.models).unwrap();
    std::fs::write(p3.models.join("m-00003-of-00003.gguf.part"), &data[2]).unwrap();
    let rest = total - data[2].len() as u64;
    d.set_free_space_fn(Arc::new(move |_| Some(rest + quantize_job::margin(rest))));
    d.start_files(p3.clone(), "sp3".into(), "model", specs, vec![]).unwrap();
    assert_eq!(finished(&d, "sp3").await.state, "done");
    for q in [p, p2, p3] {
        let _ = std::fs::remove_dir_all(&q.home);
    }
}

#[tokio::test]
async fn cancelling_removes_every_partial_file() {
    let (m, port, data, mut specs) = split_setup().await;
    specs[1] = spec(port, "slow", SHARDS[1], &vec![0u8; 5_000_000]);
    let p = home("cancel");
    let d = downloads();
    d.start_files(p.clone(), "cn".into(), "model", specs, vec![]).unwrap();
    for _ in 0..500 {
        if m.log.lock().unwrap().iter().any(|(n, _)| n == "slow") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!names(&p).is_empty() && data.len() == 3);
    d.cancel("cn");
    let end = finished(&d, "cn").await;
    assert_eq!(code_of(&end), "err_cancelled");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(names(&p).is_empty(), "{:?}", names(&p));
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn bad_lists_are_refused_before_a_job_exists() {
    let (_m, port, data, specs) = split_setup().await;
    let p = home("plan");
    let d = downloads();
    let mut c = specs.clone();
    c[0].name = "../x.gguf".into();
    let mut e = specs.clone();
    e[2].sha256 = "abc".into();
    let mut f = specs.clone();
    f[1].name = SHARDS[0].to_uppercase().replace("GGUF", "gguf");
    let g = vec![spec(port, "s1", "model.txt", &data[0])];
    for (i, bad) in [c, e, f, g, vec![]].into_iter().enumerate() {
        let err = d.start_files(p.clone(), format!("p{i}"), "model", bad, vec![]).unwrap_err();
        assert_eq!(crate::errcode::code_of(&err).as_deref(), Some("err_dl_plan"), "case {i}: {err}");
    }
    assert!(d.list().is_empty());
    let _ = std::fs::remove_dir_all(&p.home);
}

#[tokio::test]
async fn a_catalog_split_entry_downloads_its_shards_and_the_mmproj_as_one_job() {
    use crate::catalog::{MmprojFile, SplitPart};
    let data = shard_data();
    let mm = blob(9, 4_321);
    let (_m, port) = mock(vec![("s1", data[0].clone()), ("s2", data[1].clone()), ("s3", data[2].clone()), ("mm", mm.clone())]).await;
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let parts: Vec<SplitPart> = (0..3).map(|i| SplitPart { file: SHARDS[i], url: leak(format!("http://127.0.0.1:{port}/f/s{}", i + 1)), size: data[i].len() as u64, sha256: leak(hex_of(&data[i])) }).collect();
    let mmp = MmprojFile { model_id: "x", url: leak(format!("http://127.0.0.1:{port}/f/mm")), size: mm.len() as u64, sha256: leak(hex_of(&mm)), audio_languages: &[] };
    let specs = parts::specs_for_catalog(&parts, Some((&mmp, "m-00001-of-00003.mmproj.gguf".into())));
    assert_eq!(specs.len(), 4);
    let p = home("catalog");
    let d = downloads();
    d.start_files(p.clone(), "cat".into(), "model", specs, vec![]).unwrap();
    let end = finished(&d, "cat").await;
    assert_eq!(end.state, "done", "{:?}", end.message);
    assert_eq!(names(&p).len(), 4);
    assert_eq!(end.total, data.iter().map(|x| x.len() as u64).sum::<u64>() + mm.len() as u64);
    let _ = std::fs::remove_dir_all(&p.home);
}

#[test]
fn the_catalog_single_file_entries_are_untouched_and_a_split_row_must_match_its_entry() {
    use crate::catalog::*;
    for e in CATALOG {
        if parts_for(e.id).is_none() {
            assert_eq!(part_count(e), 1, "{}", e.id);
            assert!(crate::split::parse(e.file).is_none(), "{}: a plain entry is not a shard", e.id);
        }
    }
    assert!(CATALOG.len() >= 40, "the entries are all still there");
    // installed = the file (and the mmproj, if it has one), exactly as before
    let dir = std::env::temp_dir().join(format!("buriti-catinst-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let plain = CATALOG.iter().find(|e| mmproj_for(e.id).is_none()).unwrap();
    assert!(!is_installed(&dir, plain));
    std::fs::write(dir.join(plain.file), b"x").unwrap();
    assert!(is_installed(&dir, plain));
    let vis = CATALOG.iter().find(|e| mmproj_for(e.id).is_some()).unwrap();
    std::fs::write(dir.join(vis.file), b"x").unwrap();
    assert!(!is_installed(&dir, vis), "the mmproj is still missing");
    std::fs::write(dir.join(mmproj_file(vis)), b"x").unwrap();
    assert!(is_installed(&dir, vis));
    let _ = std::fs::remove_dir_all(&dir);
    // every row of SPLITS: an entry exists, its first shard is the entry's file/url/hash and the sizes add up
    for s in SPLITS {
        let e = find(s.model_id).unwrap_or_else(|| panic!("{}: no entry", s.model_id));
        assert!(s.parts.len() >= 2, "{}", s.model_id);
        assert_eq!((s.parts[0].file, s.parts[0].url, s.parts[0].sha256), (e.file, e.url, e.sha256), "{}", s.model_id);
        assert_eq!(s.parts.iter().map(|p| p.size).sum::<u64>(), e.size, "{}: entry size is the total", s.model_id);
        let sh = crate::split::names_of(e.file).unwrap_or_else(|| panic!("{}: not a shard name", e.file));
        assert_eq!(s.parts.iter().map(|p| p.file.to_string()).collect::<Vec<_>>(), sh, "{}", s.model_id);
        assert!(s.parts.iter().all(|p| p.url.starts_with("https://huggingface.co/") && p.url.ends_with(p.file) && p.sha256.len() == 64 && p.size > 0));
    }
}
