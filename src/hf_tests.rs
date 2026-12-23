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
        files: files.into_iter().map(|(p, s, h)| HfFile { path: p.into(), size: s, sha256: h.then(|| "b".repeat(64)), blob_id: None }).collect(),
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
        ("mlxtest", "gated") => base(json!("manual"), vec![]),
        ("mlxtest", n) if mlx_repos().contains_key(n) => base(json!(false), mlx_siblings(&mlx_repos()[n])),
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
    if user == "mlxtest" {
        return match mlx_repos().get(&repo).and_then(|r| r.files.get(&path)) {
            Some(d) => d.clone().into_response(),
            None => StatusCode::NOT_FOUND.into_response(),
        };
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
fn the_reader_of_the_own_engine_names_the_missing_shard_of_a_split_model() {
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
    let e = crate::native::gguf::Gguf::open(&p).err().expect("an incomplete split model must be refused");
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_split_missing"), "{e}");
    let (_, args, en) = errcode::parse(&e).unwrap();
    assert_eq!(args, ["m-00002-of-00003.gguf", "2", "3"]);
    assert!(en.contains("incomplete") && en.contains("shard 2 of 3"), "{en}");
    // and by the name alone, before anything is read
    assert_eq!(crate::split::parts_of_path(&p), Some(3));
    // read_source ignores a note that is not ours
    std::fs::write(dir.join("m.gguf.source.json"), r#"{"source":"other"}"#).unwrap();
    assert!(read_source(&dir, "m.gguf").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------------------------ MLX repositories by address (phase 2)
//
// The same fake Hugging Face as above, with a few tiny MLX repositories under the user `mlxtest`. Each test of this part takes
// `planted::LOCK`: the planted-bug test switches a check off for the whole process.

use crate::hfmodel::{
    gate::testenv::{Switch, ENV},
    testkit_model::{float_dir, mlx_dir_with, spec_qwen3, Extra, TinySpec},
    testkit_tok::toy_tokenizer_json,
};
use crate::mlx_hf::{self, git_blob_id, planted};

type RepoFiles = HashMap<String, Vec<u8>>;

struct MlxRepo {
    files: RepoFiles,
    /// files that the listing says are in LFS (with a SHA-256); the others only have the git blob id
    lfs: Vec<&'static str>,
    wrong_blob: Vec<&'static str>,
    wrong_sha: Vec<&'static str>,
}

fn mlx_repos() -> &'static HashMap<String, MlxRepo> {
    static R: OnceLock<HashMap<String, MlxRepo>> = OnceLock::new();
    R.get_or_init(|| {
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let tok = toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)]);
        let make = |edit: &dyn Fn(&mut Value)| -> RepoFiles {
            let d = mlx_dir_with(&spec, 3, 32, &Extra::default(), edit, &|_| {}).unwrap();
            let mut f = RepoFiles::new();
            f.insert("config.json".into(), std::fs::read(d.path.join("config.json")).unwrap());
            f.insert("model.safetensors".into(), std::fs::read(d.path.join("model.safetensors")).unwrap());
            f.insert("tokenizer.json".into(), tok.clone().into_bytes());
            f.insert("tokenizer_config.json".into(), b"{}".to_vec());
            f
        };
        let mut m: HashMap<String, MlxRepo> = HashMap::new();
        fn mk(files: RepoFiles, lfs: &[&'static str]) -> MlxRepo {
            MlxRepo { files, lfs: lfs.to_vec(), wrong_blob: vec![], wrong_sha: vec![] }
        }
        let st = ["model.safetensors"];
        m.insert("good".into(), mk(make(&|_| {}), &st));
        m.insert("lfstok".into(), mk(make(&|_| {}), &["model.safetensors", "tokenizer.json"]));
        m.insert("vision".into(), mk(make(&|c| c["vision_config"] = json!({ "depth": 1 })), &st));
        m.insert("moe".into(), mk(make(&|c| c["num_experts"] = json!(8)), &st));
        m.insert("bits7".into(), mk(make(&|c| c["quantization"] = json!({ "group_size": 32, "bits": 7 })), &st));
        m.insert("mxfp4".into(), mk(make(&|c| c["quantization"] = json!({ "group_size": 32, "bits": 4, "mode": "mxfp4" })), &st));
        m.insert("phi".into(), mk(make(&|c| { c["model_type"] = json!("gemma2"); c["architectures"] = json!(["Gemma2ForCausalLM"]); }), &st)); // an architecture the engine reads from no folder (phi3 and gemma3 are read since a21)
        let mut notok = make(&|_| {});
        notok.remove("tokenizer.json");
        m.insert("notok".into(), mk(notok, &st));
        let mut nost = make(&|_| {});
        nost.remove("model.safetensors");
        m.insert("nost".into(), mk(nost, &[]));
        // float repositories (the Safetensors tab): same files, bf16 weights, no quantization section
        let fmake = |edit: &dyn Fn(&mut Value)| -> RepoFiles {
            let d = float_dir(&spec, 3, &Extra::default());
            let mut c: Value = serde_json::from_slice(&std::fs::read(d.path.join("config.json")).unwrap()).unwrap();
            edit(&mut c);
            let mut f = RepoFiles::new();
            f.insert("config.json".into(), c.to_string().into_bytes());
            f.insert("model.safetensors".into(), std::fs::read(d.path.join("model.safetensors")).unwrap());
            f.insert("tokenizer.json".into(), tok.clone().into_bytes());
            f.insert("tokenizer_config.json".into(), b"{}".to_vec());
            f
        };
        m.insert("fgood".into(), mk(fmake(&|_| {}), &st));
        m.insert("fbadsha".into(), mk(fmake(&|_| {}), &st));
        m.get_mut("fbadsha").unwrap().wrong_sha.push("model.safetensors");
        // a repository whose config.json says "float" but whose weights are the packed MLX ones: only the folder itself can tell
        let mut liar = make(&|_| {});
        let mut c: Value = serde_json::from_slice(&liar["config.json"]).unwrap();
        c.as_object_mut().unwrap().remove("quantization");
        c.as_object_mut().unwrap().remove("quantization_config");
        liar.insert("config.json".into(), c.to_string().into_bytes());
        m.insert("liar".into(), mk(liar, &st));
        m.insert("badblob".into(), mk(make(&|_| {}), &st));
        m.get_mut("badblob").unwrap().wrong_blob.push("config.json");
        m.insert("badsha".into(), mk(make(&|_| {}), &st));
        m.get_mut("badsha").unwrap().wrong_sha.push("model.safetensors");
        let mut garbage = make(&|_| {});
        garbage.insert("model.safetensors".into(), vec![0xFFu8; 64]);
        m.insert("badweights".into(), mk(garbage, &st));
        // an index plus a second copy of the weights: only the shard the index names may be downloaded
        let d = mlx_dir_with(&spec, 3, 32, &Extra::default(), &|_| {}, &|_| {}).unwrap();
        let names: Vec<String> = crate::hfmodel::safetensors::StDir::open(&d.path).unwrap().names().map(str::to_string).collect();
        let wm: serde_json::Map<String, Value> = names.into_iter().map(|n| (n, json!("model.safetensors"))).collect();
        let mut ix = make(&|_| {});
        ix.insert("model.safetensors.index.json".into(), json!({ "metadata": {}, "weight_map": wm }).to_string().into_bytes());
        let copy = ix["model.safetensors"].clone();
        ix.insert("consolidated.safetensors".into(), copy);
        m.insert("index".into(), mk(ix, &["model.safetensors", "consolidated.safetensors"]));
        // the index left over from the sharded original beside the repacked single file
        let mut stale = make(&|_| {});
        stale.insert("model.safetensors.index.json".into(), json!({ "metadata": {}, "weight_map": { "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors" } }).to_string().into_bytes());
        m.insert("staleindex".into(), mk(stale, &["model.safetensors"]));
        m
    })
}

fn mlx_siblings(r: &MlxRepo) -> Vec<Value> {
    let mut names: Vec<&String> = r.files.keys().collect();
    names.sort();
    let mut v: Vec<Value> = names
        .into_iter()
        .map(|p| {
            let d = &r.files[p];
            let blob = if r.wrong_blob.contains(&p.as_str()) { "0".repeat(40) } else { git_blob_id(d) };
            if r.lfs.contains(&p.as_str()) {
                let sha = if r.wrong_sha.contains(&p.as_str()) { sha_of(b"something else") } else { sha_of(d) };
                json!({ "rfilename": p, "blobId": blob, "size": d.len(), "lfs": { "sha256": sha, "size": d.len() } })
            } else {
                json!({ "rfilename": p, "blobId": blob, "size": d.len() })
            }
        })
        .collect();
    // things a real repository has that an MLX folder does not need (and one in a sub-folder)
    v.push(json!({ "rfilename": "README.md", "blobId": "1".repeat(40), "size": 10 }));
    v.push(json!({ "rfilename": "sub/model.safetensors", "blobId": "2".repeat(40), "size": 10 }));
    v
}

/// The requests of the MLX fixtures since `n0` (the GGUF tests share the fake server and run at the same time).
fn seen_since(n0: usize) -> Vec<String> {
    requests().lock().unwrap()[n0..].iter().filter(|l| l.contains("mlxtest/")).cloned().collect()
}

fn n_requests() -> usize {
    requests().lock().unwrap().len()
}

fn fetched(log: &[String], repo: &str, file: &str) -> bool {
    log.iter().any(|l| l.starts_with(&format!("get mlxtest/{repo}@")) && l.ends_with(&format!(" {file}")))
}

fn mlx_dir_of(r: &Rig, id: &str) -> PathBuf {
    r.models.join("mlx").join(id)
}

#[test]
fn which_files_make_the_folder_is_decided_from_the_listing_alone() {
    use crate::mlx_hf::{wanted, Wanted};
    let f = |p: &str, size: u64, sha: bool, blob: bool| HfFile { path: p.into(), size, sha256: sha.then(|| "a".repeat(64)), blob_id: blob.then(|| "b".repeat(40)) };
    let l = |files: Vec<HfFile>| Listing { sha: None, license: None, tags: vec![], files };
    let base = || vec![f("config.json", 900, false, true), f("tokenizer.json", 5000, false, true), f("model.safetensors", 1 << 30, true, true)];
    let ok = wanted("u/r", &l(base())).unwrap();
    assert_eq!(ok.iter().map(|w| w.name.as_str()).collect::<Vec<_>>(), ["config.json", "tokenizer.json", "model.safetensors"]);
    assert_eq!(ok[2], Wanted { name: "model.safetensors".into(), size: 1 << 30, sha256: Some("a".repeat(64)), blob_id: Some("b".repeat(40)) });
    let code = |r: Result<Vec<Wanted>, String>| errcode::code_of(&r.unwrap_err()).unwrap();
    // missing pieces, each with its own reason
    assert_eq!(code(wanted("u/r", &l(base()[1..].to_vec()))), "err_mlx_hf_missing");
    let mut b = base();
    b.remove(1);
    assert_eq!(code(wanted("u/r", &l(b))), "err_mlx_no_tokenizer");
    assert_eq!(code(wanted("u/r", &l(base()[..2].to_vec()))), "err_mlx_hf_missing");
    // a weight without any proof, a small file without a blob id, a huge file stored outside LFS
    let mut b = base();
    b[2] = f("model.safetensors", 100, false, false);
    assert_eq!(code(wanted("u/r", &l(b))), "err_hf_no_sha");
    let mut b = base();
    b[0] = f("config.json", 900, false, false);
    assert_eq!(code(wanted("u/r", &l(b))), "err_hf_no_sha");
    let mut b = base();
    b[2] = f("model.safetensors", 200 << 20, false, true);
    assert_eq!(code(wanted("u/r", &l(b))), "err_hf_no_sha");
    // an empty file, odd names, other files and sub-folders are never taken
    let mut b = base();
    b[0] = f("config.json", 0, false, true);
    assert_eq!(code(wanted("u/r", &l(b))), "err_dl_plan");
    let mut b = base();
    for n in ["README.md", ".gitattributes", "x.bin", "a/b.safetensors", "..\\evil.safetensors", "c:x.safetensors", "w.safetensors.part", "tokenizer.model"] {
        b.push(f(n, 10, true, true));
    }
    assert_eq!(wanted("u/r", &l(b)).unwrap().len(), 3);
    // names with capital letters in the extension still count as weights
    let mut b = base();
    b.push(f("model-2.SAFETENSORS", 10, true, true));
    assert_eq!(wanted("u/r", &l(b)).unwrap().len(), 4);
}

#[test]
fn a_repository_address_keeps_the_revision_and_ignores_a_file() {
    for (input, repo, rev) in [
        ("mlx-community/Qwen3-0.6B-4bit", "mlx-community/Qwen3-0.6B-4bit", "main"),
        ("https://huggingface.co/mlx-community/Qwen3-0.6B-4bit", "mlx-community/Qwen3-0.6B-4bit", "main"),
        ("https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/abc123", "mlx-community/Qwen3-0.6B-4bit", "abc123"),
        ("https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/blob/main/config.json", "mlx-community/Qwen3-0.6B-4bit", "main"),
        ("hf.co/u/r/resolve/v1/model.safetensors", "u/r", "v1"),
    ] {
        let t = parse_repo_input(input).unwrap();
        assert_eq!((t.repo.as_str(), t.rev.as_str(), t.file.is_none()), (repo, rev, true), "{input}");
    }
    // the same links stay refused for the GGUF version, and the host rules are the same for both
    assert_eq!(errcode::code_of(&parse_input("https://huggingface.co/u/r/blob/main/config.json").unwrap_err()).unwrap(), "err_hf_not_gguf");
    let userinfo = format!("https://user{}huggingface.co/u/r", '@'); // built, so the source has no e-mail-looking text
    for bad in ["", "http://huggingface.co/u/r", "https://evil.example/u/r", "https://huggingface.co/u", userinfo.as_str(), "u/r/extra/more/segments?x"] {
        assert!(parse_repo_input(bad).is_err(), "{bad}");
    }
    assert_eq!(mlx_hf::folder_id("mlx-community/Qwen3-0.6B-4bit").unwrap(), "mlx-community--Qwen3-0.6B-4bit");
    assert!(mlx_hf::folder_id(&format!("{}/{}", "a".repeat(60), "b".repeat(60))).is_err(), "longer than 100 characters");
}

#[tokio::test]
async fn the_lookup_judges_the_config_and_reads_nothing_else() {
    let _l = planted::LOCK.lock().await;
    let r = rig().await;
    let n0 = n_requests();
    let v = r.ok("/mlx/hf/lookup", &json!({ "input": "mlxtest/good" })).await;
    assert_eq!((v["repo"].clone(), v["arch"].clone(), v["quant"].clone(), v["id"].clone()), (json!("mlxtest/good"), json!("qwen3"), json!("4bit"), json!("mlxtest--good")));
    assert_eq!((v["files"].clone(), v["installed"].clone()), (json!(4), json!(false)), "{v}");
    assert_eq!(v["revision"], json!(COMMIT));
    let log = seen_since(n0);
    assert!(fetched(&log, "good", "config.json"), "{log:?}");
    assert!(!fetched(&log, "good", "model.safetensors") && !fetched(&log, "good", "tokenizer.json"), "a lookup downloads no weight and no tokenizer: {log:?}");
    assert!(log.iter().all(|l| l.contains(&format!("@{COMMIT} ")) || l.starts_with("api ")), "every file is read from the commit of the listing: {log:?}");
    // a tokenizer in LFS is just as good
    r.ok("/mlx/hf/lookup", &json!({ "input": "https://huggingface.co/mlxtest/lfstok/tree/main" })).await;
    assert!(r.files().is_empty(), "a lookup writes nothing: {:?}", r.files());
}

#[tokio::test]
async fn most_repositories_are_refused_in_seconds_with_the_reason_before_any_weight() {
    let _l = planted::LOCK.lock().await;
    let r = rig().await;
    for (repo, want) in [
        ("vision", "err_mlx_vision"),
        ("moe", "err_mlx_moe"),
        ("bits7", "err_mlx_bits"),
        ("mxfp4", "err_mlx_mode"),
        ("phi", "err_hf_arch"),
        ("notok", "err_mlx_no_tokenizer"),
        ("nost", "err_mlx_hf_missing"),
        ("badblob", "err_mlx_hf_blob"),
        ("gated", "err_hf_gated"),
        ("unknown", "err_hf_not_found"),
    ] {
        let n0 = n_requests();
        let (st, body) = r.post("/mlx/hf/lookup", &json!({ "input": format!("mlxtest/{repo}") })).await;
        assert_eq!((st, errcode::code_of(&body).as_deref()), (400, Some(want)), "{repo}: {body}");
        let log = seen_since(n0);
        assert!(!fetched(&log, repo, "model.safetensors"), "{repo}: no weight was requested: {log:?}");
    }
    // addresses that are not repositories never reach the network
    let n0 = n_requests();
    for bad in ["", "not a repo", "https://example.com/u/r", "http://huggingface.co/u/r"] {
        let (st, _) = r.post("/mlx/hf/lookup", &json!({ "input": bad })).await;
        assert_eq!(st, 400, "{bad}");
    }
    assert!(seen_since(n0).is_empty());
}

#[tokio::test]
async fn a_good_repository_is_downloaded_from_the_pinned_commit_checked_and_listed() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    let r = rig().await;
    let n0 = n_requests();
    let v = r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/good" })).await;
    assert_eq!((v["job"].clone(), v["id"].clone()), (json!("mlx:mlxtest--good"), json!("mlxtest--good")));
    let j = r.finished("mlx:mlxtest--good").await;
    assert_eq!(j["state"], "done", "{j}");
    let dir = mlx_dir_of(&r, "mlxtest--good");
    for (name, data) in &mlx_repos()["good"].files {
        assert_eq!(&std::fs::read(dir.join(name)).unwrap(), data, "{name}");
    }
    assert!(!dir.join("README.md").exists() && !dir.join("sub").exists(), "only the files of the folder are taken");
    let log = seen_since(n0);
    assert!(log.iter().filter(|l| l.starts_with("get ")).all(|l| l.contains(&format!("@{COMMIT} "))), "{log:?}");
    assert!(!r.models.join("mlx").join("mlxtest--good.partdir").exists());
    // the whole folder passes the same judgement as a folder picked on disk
    assert!(crate::hfmodel::arch::inspect(&dir).is_ok());
    // listed beside the catalog, with where it came from
    let cat = r.json("/mlx/catalog").await;
    let added = cat["added"].as_array().unwrap();
    assert_eq!(added.len(), 1, "{cat}");
    assert_eq!((added[0]["id"].clone(), added[0]["source"]["repo"].clone(), added[0]["source"]["revision"].clone()), (json!("mlxtest--good"), json!("mlxtest/good"), json!(COMMIT)));
    // a second try is refused and nothing is requested for it
    let n1 = n_requests();
    let (st, body) = r.post("/mlx/hf/download", &json!({ "input": "mlxtest/good" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_hf_exists"));
    assert!(seen_since(n1).is_empty());
    // removing it takes the note too
    let (st, _) = r.post("/mlx/remove", &json!({ "id": "mlxtest--good" })).await;
    assert_eq!(st, 200);
    assert!(!dir.exists() && !mlx_hf::note_path(&r.models, "mlxtest--good").exists());
    assert!(r.json("/mlx/catalog").await["added"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn the_macos_gate_stops_the_download_before_any_request() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if cfg!(target_os = "macos") {
        return;
    }
    let _s = Switch::set(None);
    let r = rig().await;
    let n0 = n_requests();
    let (st, body) = r.post("/mlx/hf/download", &json!({ "input": "mlxtest/good" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_mlx_platform"));
    // since the Safetensors tab (float folders are allowed everywhere) the answer comes after the listing and config.json of the
    // pinned commit, never after a weight: no weight, tokenizer or folder is requested
    let log = seen_since(n0);
    assert!(!fetched(&log, "good", "model.safetensors") && !fetched(&log, "good", "tokenizer.json"), "{log:?}");
    assert!(!r.models.join("mlx").exists());
    // the lookup is data only and works everywhere
    r.ok("/mlx/hf/lookup", &json!({ "input": "mlxtest/good" })).await;
}

#[tokio::test]
async fn a_tampered_or_damaged_download_leaves_nothing_behind() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    let r = rig().await;
    // the listing promises another SHA-256 than the weights have
    r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/badsha" })).await;
    let j = r.finished("mlx:mlxtest--badsha").await;
    assert_eq!((j["state"].clone(), errcode::code_of(j["message"].as_str().unwrap()).unwrap()), (json!("error"), "err_sha".to_string()), "{j}");
    assert!(!mlx_dir_of(&r, "mlxtest--badsha").exists());
    // a small file whose bytes do not match the published blob id is refused before the job exists
    let n0 = n_requests();
    let (st, body) = r.post("/mlx/hf/download", &json!({ "input": "mlxtest/badblob" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_mlx_hf_blob"));
    assert!(!fetched(&seen_since(n0), "badblob", "model.safetensors"));
    assert!(!mlx_dir_of(&r, "mlxtest--badblob").exists() && !mlx_hf::note_path(&r.models, "mlxtest--badblob").exists());
    // the weights are the published bytes but not a model: judged before the folder appears, then deleted
    r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/badweights" })).await;
    let j = r.finished("mlx:mlxtest--badweights").await;
    assert_eq!(j["state"], "error", "{j}");
    let c = errcode::code_of(j["message"].as_str().unwrap()).unwrap();
    assert!(c.starts_with("err_st_"), "{c}");
    assert!(!mlx_dir_of(&r, "mlxtest--badweights").exists() && !r.models.join("mlx").join("mlxtest--badweights.partdir").exists());
    // a repository the config check refuses never starts a job
    let (st, body) = r.post("/mlx/hf/download", &json!({ "input": "mlxtest/vision" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_mlx_vision"));
    assert!(r.json("/downloads").await.as_array().unwrap().iter().all(|p| p["id"] != "mlx:mlxtest--vision"));
}

#[tokio::test]
async fn an_index_decides_which_shards_are_downloaded() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    let r = rig().await;
    let n0 = n_requests();
    r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/index" })).await;
    assert_eq!(r.finished("mlx:mlxtest--index").await["state"], "done");
    let log = seen_since(n0);
    assert!(fetched(&log, "index", "model.safetensors") && !fetched(&log, "index", "consolidated.safetensors"), "{log:?}");
    let dir = mlx_dir_of(&r, "mlxtest--index");
    assert!(dir.join("model.safetensors.index.json").is_file() && !dir.join("consolidated.safetensors").exists());
    assert!(crate::hfmodel::arch::inspect(&dir).is_ok());
}

#[tokio::test]
async fn a_stale_index_beside_one_model_file_downloads_and_loads() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    let r = rig().await;
    r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/staleindex" })).await;
    assert_eq!(r.finished("mlx:mlxtest--staleindex").await["state"], "done");
    assert!(crate::hfmodel::arch::inspect(&mlx_dir_of(&r, "mlxtest--staleindex")).is_ok());
}

/// CLAUDE.md rule 3: each check above must be able to fail. With one check switched off the same repository gets through.
#[tokio::test]
async fn planted_bugs_let_the_bad_repositories_through() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(Some("1"));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            planted::BUG.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let _reset = Reset;
    let r = rig().await;
    let bug = |n: u8| planted::BUG.store(n, std::sync::atomic::Ordering::SeqCst);
    // 1: the blob id is not compared
    assert_eq!(code(&r.post("/mlx/hf/lookup", &json!({ "input": "mlxtest/badblob" })).await.1), "err_mlx_hf_blob");
    bug(1);
    let (st, body) = r.post("/mlx/hf/lookup", &json!({ "input": "mlxtest/badblob" })).await;
    assert_eq!(st, 200, "without the blob check the tampered config would be accepted: {body}");
    // 2: the config checks are skipped
    bug(2);
    for repo in ["vision", "bits7", "moe"] {
        let (st, body) = r.post("/mlx/hf/lookup", &json!({ "input": format!("mlxtest/{repo}") })).await;
        assert_eq!(st, 200, "{repo}: {body}");
    }
    // 3: the folder is not judged after the download: the garbage weights are installed
    bug(3);
    r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/badweights" })).await;
    assert_eq!(r.finished("mlx:mlxtest--badweights").await["state"], "done");
    assert!(mlx_dir_of(&r, "mlxtest--badweights").is_dir());
    bug(0);
    assert!(crate::hfmodel::arch::inspect(&mlx_dir_of(&r, "mlxtest--badweights")).is_err(), "and the judgement of the folder does see the damage");
}

// ------------------------------------------------------------------------------------ Safetensors tab (float repositories)

#[tokio::test]
async fn a_float_repository_downloads_on_any_platform_through_the_st_route_with_kind_st() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    let v = r.ok("/st/hf/download", &json!({ "input": "mlxtest/fgood" })).await;
    assert_eq!((v["job"].clone(), v["id"].clone()), (json!("st:mlxtest--fgood"), json!("mlxtest--fgood")));
    let j = r.finished("st:mlxtest--fgood").await;
    assert_eq!((j["state"].clone(), j["kind"].clone()), (json!("done"), json!("st")), "{j}");
    let dir = mlx_dir_of(&r, "mlxtest--fgood");
    for (name, data) in &mlx_repos()["fgood"].files {
        assert_eq!(&std::fs::read(dir.join(name)).unwrap(), data, "{name}");
    }
    assert!(crate::hfmodel::gate::folder_is_float(&dir) && crate::hfmodel::arch::inspect(&dir).is_ok());
    let cat = r.json("/st/catalog").await;
    let added = cat["added"].as_array().unwrap();
    assert_eq!((added.len(), added[0]["id"].clone(), added[0]["source"]["repo"].clone()), (1, json!("mlxtest--fgood"), json!("mlxtest/fgood")), "{cat}");
    // the lookup (data only) says float
    let l = r.ok("/mlx/hf/lookup", &json!({ "input": "mlxtest/fgood" })).await;
    assert_eq!(l["quant"], json!("float"));
}

#[tokio::test]
async fn the_mlx_route_also_takes_a_float_repository_off_macos_and_still_refuses_a_quantized_one() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if cfg!(target_os = "macos") {
        return;
    }
    let _s = Switch::set(None);
    let r = rig().await;
    let n0 = n_requests();
    let (st, body) = r.post("/mlx/hf/download", &json!({ "input": "mlxtest/good" })).await;
    assert_eq!((st, code(&body).as_str()), (400, "err_mlx_platform"), "{body}");
    assert!(!fetched(&seen_since(n0), "good", "model.safetensors"));
    assert!(!r.models.join("mlx").join("mlxtest--good").exists());
    let v = r.ok("/mlx/hf/download", &json!({ "input": "mlxtest/fgood" })).await;
    assert_eq!(v["job"], json!("mlx:mlxtest--fgood"));
    assert_eq!(r.finished("mlx:mlxtest--fgood").await["state"], "done");
}

#[tokio::test]
async fn the_st_route_refuses_a_quantized_repository_before_any_weight_is_requested() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    for sw in [None, Some("1")] {
        let _s = Switch::set(sw);
        let r = rig().await;
        let n0 = n_requests();
        let (st, body) = r.post("/st/hf/download", &json!({ "input": "mlxtest/good" })).await;
        assert_eq!((st, code(&body).as_str()), (400, "err_st_not_float"), "{sw:?}: {body}");
        let log = seen_since(n0);
        assert!(!fetched(&log, "good", "model.safetensors") && !fetched(&log, "good", "tokenizer.json"), "{log:?}");
        assert!(!r.models.join("mlx").exists());
        assert!(r.state.downloads.list().is_empty());
    }
}

#[tokio::test]
async fn a_float_repository_with_a_wrong_sha256_leaves_no_folder_and_a_lying_config_is_caught_by_the_folder() {
    let _l = planted::LOCK.lock().await;
    let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Switch::set(None);
    let r = rig().await;
    r.ok("/st/hf/download", &json!({ "input": "mlxtest/fbadsha" })).await;
    let j = r.finished("st:mlxtest--fbadsha").await;
    assert_eq!(j["state"], "error", "{j}");
    assert_eq!(code(j["message"].as_str().unwrap()).as_str(), "err_sha", "{j}");
    assert!(!mlx_dir_of(&r, "mlxtest--fbadsha").exists());
    // config says float, the weights are packed: judged again from the folder after the download, then deleted
    r.ok("/st/hf/download", &json!({ "input": "mlxtest/liar" })).await;
    let j = r.finished("st:mlxtest--liar").await;
    assert_eq!(j["state"], "error", "{j}");
    assert!(!mlx_dir_of(&r, "mlxtest--liar").exists() && !r.models.join("mlx").join("mlxtest--liar.partdir").exists());
}

// ------------------------------------------------------------------------------------ NET-14: the link of a source note
//
// Planted bugs (`BURITI_PLANT_A40_NET=<n>`): 10 the GGUF note keeps any link -> a40_net_gguf_source_note_page_is_a_hugging_face_link;
// 11 the MLX note keeps any link -> a40_net_mlx_source_note_page_is_a_hugging_face_link.

fn a40_note_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-a40note-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const A40_BAD_PAGES: [&str; 5] = ["javascript:alert(1)", "http://huggingface.co/user/repo", "https://huggingface.co.evil.example/user/repo", "data:text/html,x", "//huggingface.co/x"];

#[test]
fn a40_net_gguf_source_note_page_is_a_hugging_face_link() {
    let dir = a40_note_dir("gguf");
    let note = dir.join(crate::split::source_note_name("m.gguf"));
    let page_of = |page: &str| {
        std::fs::write(&note, json!({ "source": "huggingface", "repo": "user/repo", "page": page, "license": "mit" }).to_string()).unwrap();
        read_source(&dir, "m.gguf").expect("a note of ours")["page"].clone()
    };
    assert_eq!(page_of("https://huggingface.co/user/repo"), "https://huggingface.co/user/repo", "the link Buriti writes is kept");
    for bad in A40_BAD_PAGES {
        assert_eq!(page_of(bad), "", "{bad} must not come back as a link");
    }
    assert_eq!(read_source(&dir, "m.gguf").unwrap()["repo"], "user/repo", "the other fields stay");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a40_net_mlx_source_note_page_is_a_hugging_face_link() {
    let models = a40_note_dir("mlx");
    std::fs::create_dir_all(models.join("mlx")).unwrap();
    let page_of = |page: &str| {
        std::fs::write(crate::mlx_hf::note_path(&models, "user--repo"), json!({ "source": "huggingface", "repo": "user/repo", "page": page, "license": "mit" }).to_string()).unwrap();
        crate::mlx_hf::read_source(&models, "user--repo").expect("a note of ours")["page"].clone()
    };
    assert_eq!(page_of("https://huggingface.co/user/repo"), "https://huggingface.co/user/repo");
    for bad in A40_BAD_PAGES {
        assert_eq!(page_of(bad), "", "{bad} must not come back as a link");
    }
    let _ = std::fs::remove_dir_all(&models);
}
