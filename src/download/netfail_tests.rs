//! D147: every download path says WHICH host failed and WHAT KIND of failure, against loopback servers: a closed port
//! (refused), a firewall page (HTML 403), a proxy login request (407), a server that never answers (timeout), a name that
//! does not exist (DNS) and a connection cut in the middle of a file (not a block). No real network, no TLS server: an
//! untrusted certificate needs a TLS server with a private CA, which cannot be made here without a new dependency, so that
//! kind is covered only by the classification of its error text (`netfail_tests.rs`).

use tokio::{io::AsyncReadExt, io::AsyncWriteExt, net::TcpListener};

use super::*;
use crate::errcode::{code_of, english, parse};

/// A server that answers every connection with the same raw bytes (`body_len` announces more than is sent when `cut`).
async fn canned(status: &'static str, headers: &'static str, body: &'static str, announce: usize) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else { return };
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf).await;
                let head = format!("HTTP/1.1 {status}\r\n{headers}Content-Length: {announce}\r\nConnection: close\r\n\r\n");
                let _ = s.write_all(head.as_bytes()).await;
                let _ = s.write_all(body.as_bytes()).await;
                let _ = s.shutdown().await;
            });
        }
    });
    port
}

/// A server that accepts and never answers.
async fn hang() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        let mut keep = Vec::new();
        while let Ok((s, _)) = l.accept().await {
            keep.push(s);
        }
    });
    port
}

async fn closed() -> u16 {
    TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().port()
}

fn url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/file.gguf")
}

fn temp(name: &str) -> PathBuf {
    let mut id = [0u8; 6];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-netfail-{name}-{}-{}", std::process::id(), hex(&id)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn paths_in(dir: &Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

const ZERO: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const HTML: &str = "Content-Type: text/html\r\n";

async fn fetch(d: &Downloads, u: &str, dir: &Path) -> String {
    let cancel = AtomicBool::new(false);
    d.fetch("t", u, &dir.join("x.part"), ZERO, &cancel, 0, 0).await.expect_err("must fail")
}

fn assert_host_kind(e: &str, want: &str, host: &str) {
    assert_eq!(code_of(e).as_deref(), Some(want), "{e}");
    let (_, args, en) = parse(e).unwrap();
    assert_eq!(args[0], host, "{e}");
    assert!(en.contains(host), "{en}");
}

#[tokio::test]
async fn a_model_download_names_the_host_and_the_kind_of_every_failure() {
    let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::netcfg::reset_for_test();
    let dir = temp("fetch");
    let d = Downloads::new();

    // refused (a firewall that rejects, or nothing listening)
    let e = fetch(&d, &url(closed().await), &dir).await;
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    assert!(english(&e).contains("ask IT") && english(&e).contains("huggingface.co"), "{e}");

    // a firewall page, a legal block, a proxy that wants a login
    let page = canned("403 Forbidden", HTML, "<html>Blocked by company policy</html>", 38).await;
    let e = fetch(&d, &url(page), &dir).await;
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    assert!(english(&e).contains("HTTP 403"), "{e}");
    let legal = canned("451 Unavailable For Legal Reasons", HTML, "x", 1).await;
    assert_host_kind(&fetch(&d, &url(legal), &dir).await, "err_dl_blocked", "127.0.0.1");
    let auth = canned("407 Proxy Authentication Required", "Proxy-Authenticate: Basic\r\n", "", 0).await;
    let e = fetch(&d, &url(auth), &dir).await;
    assert_host_kind(&e, "err_dl_proxy", "127.0.0.1");
    assert!(english(&e).contains("proxy setting"), "{e}");

    // a 403 that is an API answer, a 404 and a 500 are the site's answers, not a block: the old coded error stays
    let api = canned("403 Forbidden", "Content-Type: application/json\r\n", "{}", 2).await;
    assert_eq!(code_of(&fetch(&d, &url(api), &dir).await).as_deref(), Some("err_server_error"));
    let nf = canned("404 Not Found", HTML, "", 0).await;
    assert_eq!(code_of(&fetch(&d, &url(nf), &dir).await).as_deref(), Some("err_server_error"));
    let boom = canned("500 Internal Server Error", HTML, "", 0).await;
    assert_eq!(code_of(&fetch(&d, &url(boom), &dir).await).as_deref(), Some("err_server_error"));

    // a name that does not exist
    let e = fetch(&d, "http://buriti-test.invalid:9/file.gguf", &dir).await;
    assert_host_kind(&e, "err_dl_dns", "buriti-test.invalid");

    // a connection cut in the middle of a file is a dropped connection, not a blocked site
    let cut = canned("200 OK", "", "only ten b", 1000).await;
    let e = fetch(&d, &url(cut), &dir).await;
    assert_eq!(code_of(&e).as_deref(), Some("err_network"), "{e}");

    // a server that never answers: the read timeout (60 s in the program, short here) says timeout and the host
    let slow = hang().await;
    *d.http.lock().unwrap() = (crate::netcfg::generation(), reqwest::Client::builder().no_proxy().read_timeout(Duration::from_millis(300)).build().unwrap());
    let e = fetch(&d, &url(slow), &dir).await;
    assert_host_kind(&e, "err_dl_timeout", "127.0.0.1");
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn the_release_lists_of_github_report_the_same_way() {
    let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::netcfg::reset_for_test();
    let dir = temp("github");
    let p = paths_in(&dir);
    let d = Downloads::new();
    let cancel = AtomicBool::new(false);
    let prefix = "http://127.0.0.1/";
    let page = canned("403 Forbidden", HTML, "<html>blocked</html>", 20).await;
    let limit = canned("403 Forbidden", "Content-Type: application/json\r\nx-ratelimit-remaining: 0\r\n", "{}", 2).await;
    // the whisper.cpp package
    let e = d.whisper_engine_job(&p, "whisper-bin-x64.zip", &url(closed().await), prefix, &cancel).await.unwrap_err();
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    let e = d.whisper_engine_job(&p, "whisper-bin-x64.zip", &url(page), prefix, &cancel).await.unwrap_err();
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    // the GitHub rate limit is a 403 too, and is NOT a block
    let e = d.whisper_engine_job(&p, "whisper-bin-x64.zip", &url(limit), prefix, &cancel).await.unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_github_resp"), "{e}");
    // the CUDA package (the plan and the job share the list reader)
    let e = d.cuda_plan(12, crate::download::cuda::Plat::Windows, &url(closed().await)).await.err().expect("must fail");
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    // the llama.cpp package reads its release list with the same helper (its URL is fixed, so the helper is called directly)
    let e = d.github_get(&url(page)).await.map(|_| ()).unwrap_err();
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn the_resumable_downloads_of_models_and_mlx_folders_report_the_same_way() {
    let dir = temp("parts");
    let d = Downloads::new();
    d.set_hf_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let cancel = AtomicBool::new(false);
    let spec = |port: u16| PartSpec { url: url(port), name: "m.gguf".into(), size: 10, sha256: ZERO.into() };
    let part = dir.join("m.gguf.part");
    let e = d.fetch_resume("t", &spec(closed().await), &part, &cancel, 0).await.unwrap_err();
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    let page = canned("403 Forbidden", HTML, "<html>blocked</html>", 20).await;
    let e = d.fetch_resume("t", &spec(page), &part, &cancel, 0).await.unwrap_err();
    assert_host_kind(&e, "err_dl_blocked", "127.0.0.1");
    let auth = canned("407 Proxy Authentication Required", "", "", 0).await;
    let e = d.fetch_resume("t", &spec(auth), &part, &cancel, 0).await.unwrap_err();
    assert_host_kind(&e, "err_dl_proxy", "127.0.0.1");
    // the whole-folder job of an MLX model goes through the same function
    let slow = hang().await;
    d.set_hf_client(reqwest::Client::builder().no_proxy().read_timeout(Duration::from_millis(300)).build().unwrap());
    let e = d.fetch_resume("t", &spec(slow), &part, &cancel, 0).await.unwrap_err();
    assert_host_kind(&e, "err_dl_timeout", "127.0.0.1");
    let _ = std::fs::remove_dir_all(dir);
}
