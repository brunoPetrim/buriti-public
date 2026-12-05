//! D131: the Hugging Face address feature. Pure tests of the address, the allowlist, the listing and the plan; and the HTTP
//! routes against a FAKE Hugging Face (a local server that the `BURITI_HF_BASE` test hook points the app at). Nothing goes
//! to the internet.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    extract::Path as AxPath,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::{Paths, Settings},
    download::Downloads,
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    errcode,
    history::HistoryStore,
    server::{router, AppState, Engines},
};

fn hex_of(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha_of(b: &[u8]) -> String {
    hex_of(&Sha256::digest(b))
}

// ------------------------------------------------------------------------------------------------ the address

#[test]
fn addresses_are_read_and_anything_else_is_refused() {
    let ok = |s: &str| parse_input(s).unwrap_or_else(|e| panic!("{s}: {e}"));
    let t = |repo: &str, file: Option<&str>, rev: &str| Target { repo: repo.into(), file: file.map(str::to_string), rev: rev.into() };
    assert_eq!(ok("https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF"), t("ggml-org/gemma-3-1b-it-GGUF", None, "main"));
    assert_eq!(ok("  ggml-org/gemma-3-1b-it-GGUF  "), t("ggml-org/gemma-3-1b-it-GGUF", None, "main"));
    assert_eq!(ok("huggingface.co/a/b/"), t("a/b", None, "main"));
    assert_eq!(ok("https://hf.co/a/b"), t("a/b", None, "main"));
    assert_eq!(ok("https://huggingface.co/a/b/tree/v1.0"), t("a/b", None, "v1.0"));
    assert_eq!(ok("https://huggingface.co/a/b/resolve/main/x-Q4_K_M.gguf?download=true"), t("a/b", Some("x-Q4_K_M.gguf"), "main"));
    assert_eq!(ok("https://huggingface.co/a/b/blob/abc123/Q4_K_M/x%20y.gguf"), t("a/b", Some("Q4_K_M/x y.gguf"), "abc123"));
    assert_eq!(ok("https://huggingface.co/a/b/discussions/3"), t("a/b", None, "main"));
    for bad in [
        "", "   ", "a", "a/", "/a/b", "a/b/c", "a b/c", "a\\b", "..", "a/..", "../b", "a/b\0", "https://huggingface.co/", "https://huggingface.co/a", "https://huggingface.co/a/b/resolve/main/x.bin",
        "https://huggingface.co/a/b/resolve/main/", "https://huggingface.co/a/b/resolve/..%2Fx/f.gguf", "https://huggingface.co/a/b/resolve/main/../x.gguf", "https://huggingface.co/a/b/resolve/main/a%5Cb.gguf",
        "https://huggingface.co/a/b/resolve/main/%2e%2e/x.gguf", "https://huggingface.co/a/b/resolve/main/%zz.gguf",
    ] {
        assert!(parse_input(bad).is_err(), "{bad:?} must be refused");
    }
    // hosts and schemes
    for host in [
        "http://huggingface.co/a/b", "ftp://huggingface.co/a/b", "https://evil.com/a/b", "https://huggingface.co.evil.com/a/b", "https://evilhuggingface.co/a/b", "https://huggingface.co{40}evil.com/a/b",
        "https://user:pw{40}huggingface.co/a/b", "https://huggingface.co:8443/a/b", "https://cdn.hf.co/a/b", "file:///a/b", "javascript:alert(1)//a/b",
    ] {
        let e = parse_input(host).unwrap_err();
        assert!(errcode::code_of(&e).is_some_and(|c| c == "err_hf_host" || c == "err_hf_input"), "{host}: {e}");
    }
    assert_eq!(errcode::code_of(&parse_input("https://evil.com/a/b").unwrap_err()).as_deref(), Some("err_hf_host"));
    assert_eq!(errcode::code_of(&parse_input("https://huggingface.co/a/b/resolve/main/x.bin").unwrap_err()).as_deref(), Some("err_hf_not_gguf"));
}

#[test]
fn the_allowlist_lets_in_only_hosts_of_the_form_hugging_face_uses() {
    let u = |s: &str| Url::parse(s).unwrap();
    let allowed = |s: &str| url_allowed(&u(s), None);
    // the real hosts: the site and the CDN it redirected to when this was written (2026-12-02)
    for ok in ["https://huggingface.co/a/b", "https://us.aws.cdn.hf.co/xet-bridge-us/x", "https://cdn-lfs.hf.co/x", "https://cas-bridge.xethub.hf.co/x", "https://cdn-lfs-us-1.hf.co/x", "https://hf.co/x", "https://cdn-lfs.huggingface.co/x"] {
        assert!(allowed(ok), "{ok}");
    }
    for bad in [
        "http://huggingface.co/a", "http://us.aws.cdn.hf.co/x", "https://evil.com/x", "https://huggingface.co.evil.com/x", "https://evilhf.co/x", "https://evilhuggingface.co/x", "https://huggingface.co{40}evil.com/x",
        "https://user{40}huggingface.co/x", "https://huggingface.co:444/x", "https://hf.co.evil.net/x", "ftp://hf.co/x", "https://127.0.0.1/x", "https://[::1]/x", "https://huggingface.co./x", "https://xhf.co/x",
    ] {
        assert!(!allowed(bad), "{bad}");
    }
    // the fake server of the tests: exactly its origin, and only while the hook is on
    let t = u("http://127.0.0.1:5555");
    assert!(url_allowed(&u("http://127.0.0.1:5555/x"), Some(&t)));
    assert!(!url_allowed(&u("http://127.0.0.1:5556/x"), Some(&t)) && !url_allowed(&u("http://127.0.0.1:5555/x"), None) && !url_allowed(&u("https://127.0.0.1:5555/x"), Some(&t)));
    assert!(!host_allowed("") && !host_allowed("co") && host_allowed("A.HF.CO"));
}

#[test]
fn the_test_hook_accepts_only_a_loopback_address() {
    // `test_origin` reads the environment: use values, not the process state of the other tests
    let parse = |v: &str| {
        let u = Url::parse(v).ok()?;
        let loopback = matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        (matches!(u.scheme(), "http" | "https") && loopback).then_some(u)
    };
    assert!(parse("http://127.0.0.1:9").is_some() && parse("http://localhost:9").is_some());
    assert!(parse("http://evil.com").is_none() && parse("file:///x").is_none() && parse("http://10.0.0.1").is_none());
    // and the source of `test_origin` really is that rule
    let src = include_str!("hf.rs");
    assert!(src.contains(r#"Some("127.0.0.1" | "localhost" | "[::1]")"#));
}

#[test]
fn a_path_is_encoded_for_the_url() {
    assert_eq!(pct_encode_path("Q4 K/a b$(1).gguf"), "Q4%20K/a%20b%24%281%29.gguf");
    assert_eq!(pct_decode("a%20b%C3%A9"), Some("a bé".to_string()));
    assert_eq!(pct_decode("%C3"), None);
}

// ------------------------------------------------------------------------------------------------- the listing

#[test]
fn the_quantization_is_guessed_from_the_name_as_a_hint() {
    for (f, q) in [
        ("gemma-3-1b-it-Q4_K_M.gguf", Some("Q4_K_M")),
        ("Q4_K_M/gpt-oss-120b-Q4_K_M-00001-of-00002.gguf", Some("Q4_K_M")),
        ("model-UD-Q4_K_XL.gguf", Some("Q4_K_XL")),
        ("x.IQ3_XXS.gguf", Some("IQ3_XXS")),
        ("x-f16.gguf", Some("F16")),
        ("x-BF16.gguf", Some("BF16")),
        ("x-MXFP4.gguf", Some("MXFP4")),
        ("qwen2.5-0.5b-instruct-q8_0.gguf", Some("Q8_0")),
        ("Qwen3-8B.gguf", None),
        ("model.gguf", None),
    ] {
        assert_eq!(guess_quant(f).as_deref(), q, "{f}");
    }
}

fn l(files: Vec<(&str, u64, bool)>) -> Listing {
    Listing {
        sha: Some("a".repeat(40)),
        license: Some("apache-2.0".into()),
        tags: vec![],
        files: files.into_iter().map(|(p, s, h)| HfFile { path: p.into(), size: s, sha256: h.then(|| "b".repeat(64)) }).collect(),
    }
}

#[test]
fn the_real_shape_of_the_listing_is_read_and_gated_is_refused() {
    // the shape seen on huggingface.co on 2026-12-02 (ggml-org/gemma-3-1b-it-GGUF), shortened
    let v = json!({
        "id": "ggml-org/gemma-3-1b-it-GGUF", "private": false, "gated": false, "sha": "f9c28bcd85737ffc5aef028638d3341d49869c27",
        "tags": ["gguf", "license:gemma", "conversational"], "cardData": { "license": "gemma" },
        "siblings": [
            { "rfilename": ".gitattributes", "blobId": "x", "size": 1700 },
            { "rfilename": "gemma-3-1b-it-Q4_K_M.gguf", "blobId": "x", "size": 806058240, "lfs": { "sha256": "8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135", "size": 806058240, "pointerSize": 134 } },
            { "rfilename": "tiny.gguf", "blobId": "x", "size": 100 },
            { "rfilename": "../evil.gguf", "size": 5, "lfs": { "sha256": "8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135", "size": 5 } },
            { "rfilename": "bad.gguf", "size": 5, "lfs": { "sha256": "nothex", "size": 5 } }
        ]
    });
    let li = parse_listing("a/b", &v).unwrap();
    assert_eq!(li.license.as_deref(), Some("gemma"));
    assert_eq!(li.sha.as_deref(), Some("f9c28bcd85737ffc5aef028638d3341d49869c27"));
    let by = |p: &str| li.files.iter().find(|f| f.path == p);
    assert_eq!(by("gemma-3-1b-it-Q4_K_M.gguf").unwrap().sha256.as_deref(), Some("8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135"));
    assert!(by("tiny.gguf").unwrap().sha256.is_none(), "a file without lfs has no published SHA-256");
    assert!(by("bad.gguf").unwrap().sha256.is_none(), "a malformed hash counts as none");
    assert!(by("../evil.gguf").is_none() && by(".gitattributes").is_none(), "unsafe paths and other file types are dropped");
    // the licence also comes from the tags
    let v2 = json!({ "tags": ["license:mit"], "siblings": [] });
    assert_eq!(parse_listing("a/b", &v2).unwrap().license.as_deref(), Some("mit"));
    // gated in every form it comes in, private, disabled
    for g in [json!("manual"), json!("auto"), json!(true)] {
        let e = parse_listing("a/b", &json!({ "gated": g, "siblings": [] })).unwrap_err();
        assert_eq!(errcode::code_of(&e).as_deref(), Some("err_hf_gated"));
    }
    for k in ["private", "disabled"] {
        assert_eq!(errcode::code_of(&parse_listing("a/b", &json!({ k: true })).unwrap_err()).as_deref(), Some("err_hf_not_found"));
    }
    assert!(parse_listing("a/b", &json!({ "gated": false, "siblings": [] })).is_ok());
}

#[test]
fn split_shards_become_one_choice_and_incomplete_groups_are_not_offered() {
    let li = l(vec![
        ("Q4_K_M/m-Q4_K_M-00001-of-00003.gguf", 10, true),
        ("Q4_K_M/m-Q4_K_M-00003-of-00003.gguf", 30, true),
        ("Q4_K_M/m-Q4_K_M-00002-of-00003.gguf", 20, true),
        ("Q8_0/m-Q8_0-00001-of-00002.gguf", 5, true), // the second shard is missing
        ("m-F16.gguf", 7, true),
        ("m-Q2_K.gguf", 3, false),
        ("mmproj-m-f16.gguf", 4, true),
        ("README.md", 1, false),
    ]);
    let c = choices(&li);
    assert_eq!(c.incomplete, 1);
    let paths: Vec<&str> = c.models.iter().map(|x| x.path.as_str()).collect();
    assert_eq!(paths, ["m-F16.gguf", "m-Q2_K.gguf", "Q4_K_M/m-Q4_K_M-00001-of-00003.gguf"]);
    let split = &c.models[2];
    assert_eq!((split.parts(), split.size, split.name.as_str(), split.quant.as_deref()), (3, 60, "m-Q4_K_M", Some("Q4_K_M")));
    assert_eq!(split.files.iter().map(|f| f.size).collect::<Vec<_>>(), [10, 20, 30], "in shard order");
    assert!(split.has_hashes() && !c.models[1].has_hashes());
    assert_eq!(c.mmproj.len(), 1, "the mmproj is listed apart, never as a model");
}

// -------------------------------------------------------------------------------------------------- the plan

fn tmp(tag: &str) -> PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-hfplan-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn target() -> Target {
    Target { repo: "user/repo".into(), file: None, rev: "main".into() }
}

#[test]
fn the_plan_names_pins_and_hashes_every_file() {
    let dir = tmp("plan");
    let li = l(vec![("Q4 K/m-00001-of-00002.gguf", 10, true), ("Q4 K/m-00002-of-00002.gguf", 20, true), ("mmproj-m.gguf", 4, true), ("a/we ird$name (1).gguf", 8, true)]);
    let c = choices(&li);
    let split = c.models.iter().find(|x| x.parts() == 2).unwrap();
    let p = plan(&target(), &li, split, c.mmproj.first(), &dir).unwrap();
    assert_eq!((p.first.as_str(), p.parts, p.total, p.id.as_str()), ("m-00001-of-00002.gguf", 2, 34, "hf:m-00001-of-00002.gguf"));
    assert_eq!(p.files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m-00001-of-00002.mmproj.gguf"]);
    let b = base();
    assert_eq!(p.files[0].url, format!("{b}/user/repo/resolve/{}/Q4%20K/m-00001-of-00002.gguf", "a".repeat(40)), "pinned to the commit of the listing, path encoded");
    assert!(p.files.iter().all(|f| f.sha256 == "b".repeat(64)));
    let note: Value = serde_json::from_str(&p.notes[0].1).unwrap();
    assert_eq!((p.notes[0].0.as_str(), note["repo"].as_str(), note["license"].as_str(), note["page"].as_str()), ("m-00001-of-00002.gguf.source.json", Some("user/repo"), Some("apache-2.0"), Some("https://huggingface.co/user/repo")));
    assert_eq!(note["files"].as_array().unwrap().len(), 3);
    // a name with odd characters becomes a plain one
    let odd = c.models.iter().find(|x| x.parts() == 1).unwrap();
    let q = plan(&target(), &li, odd, None, &dir).unwrap();
    assert_eq!(q.first, "we ird_name (1).gguf");
    assert!(crate::config::valid_model_name(&q.first));
    // a file with no published hash is refused, so is a companion without one
    let nohash = l(vec![("x.gguf", 5, false), ("y.gguf", 5, true), ("mmproj-y.gguf", 3, false)]);
    let nc = choices(&nohash);
    let e = plan(&target(), &nohash, &nc.models[0], None, &dir).unwrap_err();
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_hf_no_sha"));
    let e = plan(&target(), &nohash, &nc.models[1], nc.mmproj.first(), &dir).unwrap_err();
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_hf_no_sha"));
    // too big
    let big = l(vec![("x.gguf", MAX_TOTAL_BYTES + 1, true)]);
    assert_eq!(errcode::code_of(&plan(&target(), &big, &choices(&big).models[0], None, &dir).unwrap_err()).as_deref(), Some("err_hf_too_big"));
    // an existing file is never overwritten
    std::fs::write(dir.join("we ird_name (1).gguf"), b"x").unwrap();
    assert_eq!(errcode::code_of(&plan(&target(), &li, odd, None, &dir).unwrap_err()).as_deref(), Some("err_hf_exists"));
    std::fs::write(dir.join("m-00002-of-00002.gguf"), b"x").unwrap();
    assert_eq!(errcode::code_of(&plan(&target(), &li, split, None, &dir).unwrap_err()).as_deref(), Some("err_hf_exists"), "any shard in the way counts");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_names_that_could_leave_the_folder_or_are_reserved_are_made_plain() {
    for (i, o) in [("../../x", "_._x"), ("a/b", "a_b"), ("..", "model"), ("", "model"), ("CON", "model-CON"), ("a:b*c", "a_b_c"), ("  .hidden. ", "hidden")] {
        assert_eq!(sanitize_stem(i), o, "{i}");
    }
    assert!(sanitize_stem(&"x".repeat(500)).len() <= 120);
}

// ----------------------------------------------------------------------------------------------------- fake HF

struct Fake;
#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _r: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _r: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

fn blob(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .collect()
}

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const S: [&str; 3] = ["Q4_K_M/big-Q4_K_M-00001-of-00003.gguf", "Q4_K_M/big-Q4_K_M-00002-of-00003.gguf", "Q4_K_M/big-Q4_K_M-00003-of-00003.gguf"];

fn files() -> &'static HashMap<String, Vec<u8>> {
    static F: OnceLock<HashMap<String, Vec<u8>>> = OnceLock::new();
    F.get_or_init(|| {
        let mut m = HashMap::new();
        for (i, p) in S.iter().enumerate() {
            m.insert(p.to_string(), blob(10 + i as u64, [900, 40_000, 60_000][i]));
        }
        m.insert("tiny-Q8_0.gguf".into(), blob(20, 5_000));
        m.insert("mmproj-tiny-f16.gguf".into(), blob(21, 1_500));
        m.insert("we ird$name (1).gguf".into(), blob(22, 2_000));
        m.insert("../evil.gguf".into(), blob(23, 100));
        m.insert("redir.gguf".into(), blob(24, 100));
        m.insert("nohash.gguf".into(), blob(25, 100));
        m
    })
}

fn sibling(path: &str, hash: bool) -> Value {
    let d = &files()[path];
    if hash {
        json!({ "rfilename": path, "size": d.len(), "lfs": { "sha256": sha_of(d), "size": d.len() } })
    } else {
        json!({ "rfilename": path, "size": d.len() })
    }
}

fn requests() -> &'static Mutex<Vec<String>> {
    static R: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

async fn api(AxPath((user, repo)): AxPath<(String, String)>) -> Response {
    requests().lock().unwrap().push(format!("api {user}/{repo}"));
    let base = |gated: Value, sib: Vec<Value>| json!({ "id": format!("{user}/{repo}"), "private": false, "gated": gated, "sha": COMMIT, "tags": ["gguf", "image-text-to-text", "license:apache-2.0"], "cardData": { "license": "apache-2.0" }, "siblings": sib });
    // D147: a firewall page (HTML 403) and a proxy login request (407) are not "not found"
    match (user.as_str(), repo.as_str()) {
        ("test", "firewall") => return (StatusCode::FORBIDDEN, [(header::CONTENT_TYPE, "text/html")], "<html>Blocked by company policy</html>").into_response(),
        ("test", "proxyauth") => return StatusCode::PROXY_AUTHENTICATION_REQUIRED.into_response(),
        ("test", "apiforbidden") => return (StatusCode::FORBIDDEN, [(header::CONTENT_TYPE, "application/json")], "{\"error\":\"forbidden\"}").into_response(),
        _ => {}
    }
    let v = match (user.as_str(), repo.as_str()) {
        ("test", "split") => base(json!(false), vec![S[0], S[1], S[2], "tiny-Q8_0.gguf", "mmproj-tiny-f16.gguf", "we ird$name (1).gguf"].into_iter().map(|p| sibling(p, true)).collect()),
        ("test", "gated") => base(json!("manual"), vec![sibling("tiny-Q8_0.gguf", true)]),
        ("test", "nohash") => base(json!(false), vec![sibling("nohash.gguf", false)]),
        ("test", "redir") => base(json!(false), vec![sibling("redir.gguf", true)]),
        ("test", "evil") => base(json!(false), vec![sibling("../evil.gguf", true), sibling("tiny-Q8_0.gguf", true)]),
        _ => return (StatusCode::UNAUTHORIZED, "Invalid username or password.").into_response(),
    };
    Json(v).into_response()
}

async fn resolve(AxPath((user, repo, rev, path)): AxPath<(String, String, String, String)>) -> Response {
    requests().lock().unwrap().push(format!("get {user}/{repo}@{rev} {path}"));
    if repo == "redir" {
        // an address that is not Hugging Face's: the client must refuse to follow it
        return (StatusCode::FOUND, [(header::LOCATION, "http://127.0.0.1:9/elsewhere.gguf")]).into_response();
    }
    match files().get(&path) {
        Some(d) => d.clone().into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

fn fake_base() -> String {
    static P: OnceLock<u16> = OnceLock::new();
    let port = *P.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            rt.block_on(async move {
                let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                tx.send(l.local_addr().unwrap().port()).unwrap();
                let app = Router::new().route("/api/models/{user}/{repo}", get(api)).route("/{user}/{repo}/resolve/{rev}/{*path}", get(resolve));
                let _ = axum::serve(l, app).await;
            });
        });
        let port = rx.recv().unwrap();
        std::env::set_var("BURITI_HF_BASE", format!("http://127.0.0.1:{port}"));
        port
    });
    format!("http://127.0.0.1:{port}")
}

struct Rig {
    port: u16,
    dir: PathBuf,
    models: PathBuf,
    state: Arc<AppState>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn rig() -> Rig {
    fake_base();
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-hfui-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Fake);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings::default()),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, models: dir.join("models"), dir, state }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(60)).no_proxy().build().unwrap()
}

impl Rig {
    async fn post(&self, path: &str, body: &Value) -> (u16, String) {
        let r = client().post(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", "t").json(body).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn json(&self, path: &str) -> Value {
        let r = client().get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", "t").send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        serde_json::from_str(&r.text().await.unwrap()).unwrap()
    }
    async fn ok(&self, path: &str, body: &Value) -> Value {
        let (st, t) = self.post(path, body).await;
        assert_eq!(st, 200, "{path}: {t}");
        serde_json::from_str(&t).unwrap()
    }
    async fn finished(&self, id: &str) -> Value {
        let t0 = Instant::now();
        loop {
            let list = self.json("/downloads").await;
            if let Some(j) = list.as_array().unwrap().iter().find(|p| p["id"] == id && p["state"] != "running") {
                return j.clone();
            }
            assert!(t0.elapsed() < Duration::from_secs(60), "did not finish: {list}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    fn files(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.models).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        v.sort();
        v
    }
}

fn code(body: &str) -> String {
    errcode::code_of(body).unwrap_or_else(|| panic!("not a coded error: {body}"))
}

// ---------------------------------------------------------------------------------------------------------- routes

#[tokio::test]
async fn the_lookup_offers_choices_with_split_models_counted_once() {
    let r = rig().await;
    let v = r.ok("/hf/lookup", &json!({ "input": "https://huggingface.co/test/split" })).await;
    assert_eq!((v["repo"].as_str(), v["license"].as_str(), v["vision"].as_bool(), v["direct"].as_bool()), (Some("test/split"), Some("apache-2.0"), Some(true), Some(false)));
    let ch = v["choices"].as_array().unwrap();
    assert_eq!(ch.len(), 3, "{v}");
    let split = ch.iter().find(|c| c["parts"] == 3).unwrap();
    assert_eq!(split["id"], S[0]);
    assert_eq!(split["size"], (900 + 40_000 + 60_000) as u64);
    assert_eq!(split["quant"], "Q4_K_M");
    assert!(split["verifiable"].as_bool().unwrap());
    assert_eq!(v["mmproj"].as_array().unwrap().len(), 1);
    // the same repository as plain `user/repo`
    assert_eq!(r.ok("/hf/lookup", &json!({ "input": "test/split" })).await["choices"].as_array().unwrap().len(), 3);
    // a direct file address shows only that file
    let d = r.ok("/hf/lookup", &json!({ "input": "https://huggingface.co/test/split/resolve/main/tiny-Q8_0.gguf" })).await;
    assert_eq!((d["direct"].as_bool(), d["choices"].as_array().unwrap().len()), (Some(true), 1));
    // one shard of a split model stands for the whole model
    let d = r.ok("/hf/lookup", &json!({ "input": format!("https://huggingface.co/test/split/blob/main/{}", S[1]) })).await;
    assert_eq!(d["choices"][0]["parts"], 3);
    let (st, t) = r.post("/hf/lookup", &json!({ "input": "https://huggingface.co/test/split/resolve/main/nothere.gguf" })).await;
    assert_eq!((st, code(&t).as_str()), (400, "err_hf_file_missing"));
}

#[tokio::test]
async fn gated_missing_and_badly_addressed_repositories_are_refused_without_any_request_to_other_hosts() {
    let r = rig().await;
    for (input, c) in [("test/gated", "err_hf_gated"), ("test/nothere", "err_hf_not_found"), ("http://huggingface.co/test/split", "err_hf_host"), ("https://evil.com/test/split", "err_hf_host"), ("nonsense", "err_hf_input"), ("", "err_hf_input")] {
        let (st, t) = r.post("/hf/lookup", &json!({ "input": input })).await;
        assert_eq!((st, code(&t).as_str()), (400, c), "{input}");
        let (st, t) = r.post("/hf/download", &json!({ "input": input, "file": "tiny-Q8_0.gguf" })).await;
        assert_eq!((st, code(&t).as_str()), (400, c), "download {input}");
    }
    assert!(r.files().is_empty());
    assert!(!r.state.downloads.list().iter().any(|p| p.kind == "hf"), "no job was started");
}

#[tokio::test]
async fn a_blocked_listing_says_blocked_and_names_the_host_but_an_api_refusal_stays_not_found() {
    let r = rig().await;
    for (input, c) in [("test/firewall", "err_dl_blocked"), ("test/proxyauth", "err_dl_proxy"), ("test/apiforbidden", "err_hf_not_found")] {
        let (st, t) = r.post("/hf/lookup", &json!({ "input": input })).await;
        assert_eq!((st, code(&t).as_str()), (400, c), "{input}: {t}");
    }
    let (_, t) = r.post("/hf/lookup", &json!({ "input": "test/firewall" })).await;
    let en = errcode::english(&t);
    assert!(en.contains("127.0.0.1") && en.contains("HTTP 403") && en.contains("ask IT"), "{en}");
}

#[tokio::test]
async fn a_split_model_is_downloaded_listed_once_and_deleted_with_all_its_files() {
    let r = rig().await;
    let a = r.ok("/hf/download", &json!({ "input": "test/split", "file": S[0], "mmproj": "mmproj-tiny-f16.gguf" })).await;
    assert_eq!((a["parts"].as_u64(), a["name"].as_str()), (Some(3), Some("big-Q4_K_M-00001-of-00003.gguf")));
    let id = a["id"].as_str().unwrap().to_string();
    let end = r.finished(&id).await;
    assert_eq!(end["state"], "done", "{end}");
    assert_eq!(end["kind"], "hf");
    assert_eq!(end["total"].as_u64(), Some(900 + 40_000 + 60_000 + 1_500));
    // every file is here, byte for byte, with no leftovers; the provenance note is beside the model
    let f = r.files();
    assert_eq!(f, ["big-Q4_K_M-00001-of-00003.gguf", "big-Q4_K_M-00001-of-00003.gguf.source.json", "big-Q4_K_M-00001-of-00003.mmproj.gguf", "big-Q4_K_M-00002-of-00003.gguf", "big-Q4_K_M-00003-of-00003.gguf"]);
    for (i, s) in S.iter().enumerate() {
        let local = format!("big-Q4_K_M-0000{}-of-00003.gguf", i + 1);
        assert_eq!(std::fs::read(r.models.join(local)).unwrap(), files()[*s]);
    }
    // the downloads asked the commit, not "main"
    assert!(requests().lock().unwrap().iter().any(|q| q == &format!("get test/split@{COMMIT} {}", S[1])));
    // the list shows the split model once, with the total size, the number of parts and where it came from
    let m = r.json("/models").await;
    let list = m["models"].as_array().unwrap();
    let split: Vec<&Value> = list.iter().filter(|x| x["parts"].as_u64() == Some(3)).collect();
    assert_eq!(split.len(), 1, "{m}");
    assert_eq!(split[0]["name"], "big-Q4_K_M-00001-of-00003.gguf");
    assert_eq!(split[0]["size"].as_u64(), Some(900 + 40_000 + 60_000));
    assert_eq!(split[0]["source"]["repo"], "test/split");
    assert_eq!(split[0]["source"]["license"], "apache-2.0");
    assert_eq!(split[0]["source"]["sha256"].as_str(), Some(sha_of(&files()[S[0]]).as_str()));
    assert!(!list.iter().any(|x| x["name"].as_str().is_some_and(|n| n.contains("-00002-of") || n.contains("-00003-of"))), "later shards are not listed");
    // adding it again is refused: nothing is overwritten
    let (st, t) = r.post("/hf/download", &json!({ "input": "test/split", "file": S[0] })).await;
    assert_eq!((st, code(&t).as_str()), (400, "err_hf_exists"));
    // the model in use cannot be deleted
    r.state.settings.write().await.model = "big-Q4_K_M-00001-of-00003.gguf".into();
    let (st, t) = r.post("/models/delete", &json!({ "name": "big-Q4_K_M-00001-of-00003.gguf" })).await;
    assert_eq!((st, code(&t).as_str()), (400, "err_model_in_use"));
    assert_eq!(r.files().len(), 5);
    r.state.settings.write().await.model = String::new();
    // deleting removes every shard, the companion and the note
    let d = r.ok("/models/delete", &json!({ "name": "big-Q4_K_M-00001-of-00003.gguf" })).await;
    assert_eq!(d["removed"], 5);
    assert!(r.files().is_empty(), "{:?}", r.files());
    for bad in ["../x.gguf", "a/b.gguf", "x.txt", ""] {
        assert_eq!(r.post("/models/delete", &json!({ "name": bad })).await.0, 400, "{bad}");
    }
    assert_eq!(r.post("/models/delete", &json!({ "name": "gone.gguf" })).await.0, 404);
}

#[tokio::test]
async fn a_half_installed_split_model_is_not_listed() {
    let r = rig().await;
    std::fs::write(r.models.join("x-00001-of-00002.gguf"), b"GGUF").unwrap();
    std::fs::write(r.models.join("y-00002-of-00002.gguf"), b"GGUF").unwrap();
    std::fs::write(r.models.join("plain.gguf"), b"GGUF").unwrap();
    let names: Vec<String> = r.json("/models").await["models"].as_array().unwrap().iter().map(|x| x["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(names, ["plain.gguf"], "a first shard without its other shards, and a lone later shard, are hidden");
    std::fs::write(r.models.join("x-00002-of-00002.gguf"), b"GGUF").unwrap();
    let m = r.json("/models").await;
    let x: Vec<&Value> = m["models"].as_array().unwrap().iter().filter(|x| x["name"] == "x-00001-of-00002.gguf").collect();
    assert_eq!((x.len(), x[0]["parts"].as_u64(), x[0]["size"].as_u64()), (1, Some(2), Some(8)));
}

#[tokio::test]
async fn a_direct_file_address_downloads_that_file_and_a_file_without_a_hash_is_refused() {
    let r = rig().await;
    let a = r.ok("/hf/download", &json!({ "input": "https://huggingface.co/test/split/resolve/main/tiny-Q8_0.gguf?download=true" })).await;
    assert_eq!(a["name"], "tiny-Q8_0.gguf");
    assert_eq!(r.finished(a["id"].as_str().unwrap()).await["state"], "done");
    assert_eq!(std::fs::read(r.models.join("tiny-Q8_0.gguf")).unwrap(), files()["tiny-Q8_0.gguf"]);
    let n = r.json("/models").await;
    assert_eq!(n["models"][0]["source"]["repo"], "test/split");
    // no file chosen at all
    let (st, t) = r.post("/hf/download", &json!({ "input": "test/split" })).await;
    assert_eq!((st, code(&t).as_str()), (400, "err_hf_file_needed"));
    // a page that asks for a file the listing does not have, or for an mmproj that is not there
    let (_, t) = r.post("/hf/download", &json!({ "input": "test/split", "file": "other.gguf" })).await;
    assert_eq!(code(&t), "err_hf_file_missing");
    let (_, t) = r.post("/hf/download", &json!({ "input": "test/split", "file": "we ird$name (1).gguf", "mmproj": "nope.gguf" })).await;
    assert_eq!(code(&t), "err_hf_file_missing");
    // no published SHA-256: refused before any download
    let before = requests().lock().unwrap().iter().filter(|q| q.starts_with("get test/nohash")).count();
    let (st, t) = r.post("/hf/download", &json!({ "input": "test/nohash", "file": "nohash.gguf" })).await;
    assert_eq!((st, code(&t).as_str()), (400, "err_hf_no_sha"));
    assert_eq!(requests().lock().unwrap().iter().filter(|q| q.starts_with("get test/nohash")).count(), before);
    // an odd name is made plain; an unsafe one in the listing was never offered
    let a = r.ok("/hf/download", &json!({ "input": "test/split", "file": "we ird$name (1).gguf" })).await;
    assert_eq!(a["name"], "we ird_name (1).gguf");
    assert_eq!(r.finished(a["id"].as_str().unwrap()).await["state"], "done");
    let e = r.ok("/hf/lookup", &json!({ "input": "test/evil" })).await;
    assert_eq!(e["choices"].as_array().unwrap().len(), 1, "{e}");
    let (_, t) = r.post("/hf/download", &json!({ "input": "test/evil", "file": "../evil.gguf" })).await;
    assert_eq!(code(&t), "err_hf_file_missing");
    assert!(!r.dir.join("evil.gguf").exists() && !r.models.join("evil.gguf").exists());
}

#[tokio::test]
async fn a_redirect_to_another_address_stops_the_download_and_leaves_nothing() {
    let r = rig().await;
    let a = r.ok("/hf/download", &json!({ "input": "test/redir", "file": "redir.gguf" })).await;
    let end = r.finished(a["id"].as_str().unwrap()).await;
    assert_eq!(end["state"], "error");
    assert_eq!(code(end["message"].as_str().unwrap()), "err_hf_redirect", "{end}");
    assert!(r.files().is_empty(), "{:?}", r.files());
}

#[test]
fn the_reader_of_the_own_engine_refuses_a_split_model_with_a_clear_message() {
    // a GGUF header with `split.count` = 3 (what llama.cpp's gguf-split writes into every shard)
    let mut b: Vec<u8> = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // tensors
    b.extend_from_slice(&2u64.to_le_bytes()); // kv
    for (k, ty, v) in [("split.no", 2u32, 0u16), ("split.count", 2u32, 3u16)] {
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.resize(4096, 0);
    let dir = tmp("gguf");
    let p = dir.join("m-00001-of-00003.gguf");
    std::fs::write(&p, &b).unwrap();
    let e = crate::native::gguf::Gguf::open(&p).err().expect("a split model must be refused");
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_split_native"), "{e}");
    let (_, args, en) = errcode::parse(&e).unwrap();
    assert_eq!(args, ["3"]);
    assert!(en.contains("split in 3 files") && en.contains("llama.cpp"), "{en}");
    // and by the name alone, before anything is read
    assert_eq!(crate::split::parts_of_path(&p), Some(3));
    // read_source ignores a note that is not ours
    std::fs::write(dir.join("m.gguf.source.json"), r#"{"source":"other"}"#).unwrap();
    assert!(read_source(&dir, "m.gguf").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
