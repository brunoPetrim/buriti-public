//! D138: certificates, proxy and the connection test. The proxy and the servers are fakes on 127.0.0.1; no real network and
//! no real company proxy or TLS-inspecting network was available (a TLS server with a private CA could not be made without a
//! new dependency: the certificate check is covered by parsing, by the client building and by the failure classification).

use std::sync::{Arc, Mutex};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use super::*;

/// A throw-away self-signed CA certificate (public part only; its key was discarded).
const PEM: &str = "-----BEGIN CERTIFICATE-----
MIIBhzCCAS2gAwIBAgIUIceQ4iBFz8zbFovcRFcZUDSiWPEwCgYIKoZIzj0EAwIw
GTEXMBUGA1UEAwwOQnVyaXRpIFRlc3QgQ0EwHhcNMjYxMjAzMTA0NzAyWhcNMzYx
MTMwMTA0NzAyWjAZMRcwFQYDVQQDDA5CdXJpdGkgVGVzdCBDQTBZMBMGByqGSM49
AgEGCCqGSM49AwEHA0IABBObAygB6aHWivzLvcKWDJMfL3ukPDEQcg/qxx9vAUrm
nEXRh2V6bdSGmSSz78bVJl8CxuGDHBwim1NV13z3LnyjUzBRMB0GA1UdDgQWBBQF
lWBXeIme02UsSiidX6y3fT4ETTAfBgNVHSMEGDAWgBQFlWBXeIme02UsSiidX6y3
fT4ETTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0gAMEUCIQC6Q5FF1HK2
15wfwtx7rKhuq4ZAYlwVmlzUXKQj24dL1QIgUITyseMtZ+02igxPPsENhc9lGNVK
cbwQDmsdW+u0B74=
-----END CERTIFICATE-----
";

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

fn temp(name: &str) -> PathBuf {
    let mut id = [0u8; 6];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-net-{name}-{}-{}", std::process::id(), id.iter().map(|b| format!("{b:02x}")).collect::<String>()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn paths_in(dir: &Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

// ------------------------------------------------------------------------------------------------ certificates

#[test]
fn a_pem_file_gives_its_certificates_and_bad_files_give_coded_errors() {
    assert_eq!(parse_pem(PEM.as_bytes(), "ca.pem").unwrap().len(), 1);
    assert_eq!(parse_pem(format!("{PEM}\nsome text between\n{PEM}").as_bytes(), "ca.pem").unwrap().len(), 2, "a bundle");
    for (what, bytes, want) in [
        ("empty", &b""[..], "err_ca_empty"),
        ("text", b"this is not a certificate", "err_ca_empty"),
        ("a private key only", b"-----BEGIN PRIVATE\x20KEY-----\nAAAA\n-----END PRIVATE\x20KEY-----\n", "err_ca_empty"),
        ("broken base64", b"-----BEGIN CERTIFICATE-----\n!!!!not base64!!!!\n-----END CERTIFICATE-----\n", "err_ca_invalid"),
        ("base64 of something that is not DER", b"-----BEGIN CERTIFICATE-----\nAAAAAAAAAAAA\n-----END CERTIFICATE-----\n", "err_ca_invalid"),
    ] {
        let e = parse_pem(bytes, "ca.pem").map(|c| c.len()).expect_err(what);
        assert_eq!(code(&e), want, "{what}: {e}");
    }
    // the same, read from files
    let dir = temp("ca");
    std::fs::write(dir.join("ok.pem"), PEM).unwrap();
    assert_eq!(load_ca(&dir.join("ok.pem")).unwrap().len(), 1);
    assert_eq!(code(&load_ca(&dir.join("missing.pem")).map(|c| c.len()).unwrap_err()), "err_ca_read");
    assert_eq!(code(&load_ca(&dir).map(|c| c.len()).unwrap_err()), "err_ca_invalid", "a folder");
    let big = dir.join("big.pem");
    std::fs::write(&big, vec![b'a'; CA_MAX_BYTES as usize + 1]).unwrap();
    assert_eq!(code(&load_ca(&big).map(|c| c.len()).unwrap_err()), "err_ca_invalid", "too large to be a certificate file");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_loaded_certificates_reach_the_client_and_a_bad_file_never_breaks_downloads() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ca = parse_pem(PEM.as_bytes(), "ca.pem").unwrap();
    let a = Active { s: NetSettings::default(), password: String::new(), ca, ca_file: None, ca_error: None };
    // builds (the certificate is a valid trust anchor)
    assert!(apply_with(&a, reqwest::Client::builder()).build().is_ok());
    // with a broken BURITI_CA_FILE the state keeps the error for Settings and the client is the plain one
    let dir = temp("cabad");
    let bad = dir.join("bad.pem");
    std::fs::write(&bad, "nope").unwrap();
    let e = load_ca(&bad).map(|c| c.len()).unwrap_err();
    set_active(Active { s: NetSettings::default(), password: String::new(), ca: vec![], ca_file: Some(bad.clone()), ca_error: Some(e) });
    let st = status(&paths_in(&dir));
    assert_eq!(st["ca"]["file"], json!(bad.display().to_string()));
    assert_eq!(code(st["ca"]["error"].as_str().unwrap()), "err_ca_empty");
    assert_eq!(st["ca"]["count"], 0);
    let _ = client(|| reqwest::Client::builder()); // still builds
    reset_for_test();
    let _ = std::fs::remove_dir_all(dir);
}

// ------------------------------------------------------------------------------------------------ validation

#[test]
fn proxy_addresses_are_checked_and_normalised() {
    assert_eq!(validate_proxy_url("").unwrap(), "");
    assert_eq!(validate_proxy_url("   ").unwrap(), "");
    assert_eq!(validate_proxy_url(" http://proxy.corp.example:3128 ").unwrap(), "http://proxy.corp.example:3128");
    assert_eq!(validate_proxy_url("http://proxy.corp.example:3128/").unwrap(), "http://proxy.corp.example:3128", "the trailing slash goes");
    assert_eq!(validate_proxy_url("https://10.0.0.1:8443").unwrap(), "https://10.0.0.1:8443");
    assert_eq!(validate_proxy_url("HTTP://Proxy.Example").unwrap(), "http://proxy.example");
    for (s, want) in [
        ("proxy.corp.example:3128", "err_proxy_url"),
        ("socks5://proxy:1080", "err_proxy_url"),
        ("ftp://proxy", "err_proxy_url"),
        ("http://", "err_proxy_url"),
        ("http://proxy:99999", "err_proxy_url"),
        ("http://proxy:3128/path", "err_proxy_url"),
        ("http://proxy:3128/?a=1", "err_proxy_url"),
        ("http://proxy:3128#x", "err_proxy_url"),
        ("http://pro xy:3128", "err_proxy_url"),
        ("http://proxy\n:3128", "err_proxy_url"),
        ("http://user:secret@proxy:3128", "err_proxy_userinfo"),
        ("http://user@proxy:3128", "err_proxy_userinfo"),
    ] {
        let e = validate_proxy_url(s).expect_err(s);
        assert_eq!(code(&e), want, "{s}: {e}");
        assert!(!e.contains("secret"), "a password typed in the address is never echoed back");
    }
    assert_eq!(code(&validate_proxy_url(&format!("http://{}.example", "a".repeat(400))).unwrap_err()), "err_proxy_url");
}

#[test]
fn the_no_proxy_list_and_the_credentials_are_checked() {
    assert_eq!(validate_no_proxy(" localhost , .corp.example,10.0.0.0/8 ,, ").unwrap(), "localhost,.corp.example,10.0.0.0/8");
    assert_eq!(validate_no_proxy("").unwrap(), "");
    assert_eq!(code(&validate_no_proxy("a b").unwrap_err()), "err_no_proxy_invalid");
    assert_eq!(code(&validate_no_proxy("a\nb").unwrap_err()), "err_no_proxy_invalid");
    assert_eq!(code(&validate_no_proxy(&"h,".repeat(600)).unwrap_err()), "err_no_proxy_invalid");
    let s = NetSettings { proxy_url: "http://p:1".into(), proxy_user: "  ana  ".into(), no_proxy: "a, b".into() }.sanitize().unwrap();
    assert_eq!((s.proxy_user.as_str(), s.no_proxy.as_str()), ("ana", "a,b"));
    assert_eq!(code(&NetSettings { proxy_url: "http://p:1".into(), proxy_user: "a\0b".into(), ..Default::default() }.sanitize().unwrap_err()), "err_proxy_credentials");
    // without a proxy the user means nothing
    assert_eq!(NetSettings { proxy_user: "ana".into(), ..Default::default() }.sanitize().unwrap().proxy_user, "");
}

// ------------------------------------------------------------------------------------------------ settings round trip

#[test]
fn settings_round_trip_keep_the_password_out_of_the_json_and_out_of_the_answers() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = temp("round");
    let paths = paths_in(&dir);
    let body = json!({ "proxy_url": "http://proxy.corp.example:3128", "proxy_user": "ana", "no_proxy": "127.0.0.1,localhost", "proxy_password": "s3cret-pw" });
    save(&paths, &body).unwrap();
    let st = status(&paths);
    assert_eq!((st["proxy_url"].as_str(), st["proxy_user"].as_str(), st["no_proxy"].as_str(), st["has_password"].as_bool()), (Some("http://proxy.corp.example:3128"), Some("ana"), Some("127.0.0.1,localhost"), Some(true)));
    assert!(!st.to_string().contains("s3cret-pw"), "the answer never carries the password: {st}");
    let saved = std::fs::read_to_string(dir.join("network.json")).unwrap();
    assert!(!saved.contains("s3cret-pw") && saved.contains("ana"), "{saved}");
    assert_eq!(std::fs::read_to_string(dir.join("proxy-password.txt")).unwrap(), "s3cret-pw");
    // a new process reads the same
    reset_for_test();
    init(&paths);
    assert_eq!(status(&paths)["proxy_user"], "ana");
    assert_eq!(status(&paths)["has_password"], true);
    // no password field = keep it; an empty one = remove it
    save(&paths, &json!({ "proxy_url": "http://other:8080", "proxy_user": "ana", "no_proxy": "127.0.0.1,localhost" })).unwrap();
    assert_eq!(std::fs::read_to_string(dir.join("proxy-password.txt")).unwrap(), "s3cret-pw");
    save(&paths, &json!({ "proxy_url": "http://other:8080", "proxy_user": "ana", "no_proxy": "127.0.0.1,localhost", "proxy_password": "" })).unwrap();
    assert!(!dir.join("proxy-password.txt").exists());
    assert_eq!(status(&paths)["has_password"], false);
    // a refused field saves NOTHING (the earlier values stay)
    let before = std::fs::read_to_string(dir.join("network.json")).unwrap();
    for bad in [json!({ "proxy_url": "socks5://x:1" }), json!({ "proxy_url": "http://u:p@x:1" }), json!({ "proxy_url": "http://x:1", "no_proxy": "a b" }), json!({ "proxy_url": "http://x:1", "proxy_password": "a\u{0}b" }), json!({ "proxy_url": 5 })] {
        assert!(save(&paths, &bad).is_err(), "{bad}");
        assert_eq!(std::fs::read_to_string(dir.join("network.json")).unwrap(), before, "{bad}");
    }
    // turning the proxy off clears the rest, the password included
    save(&paths, &json!({ "proxy_url": "http://x:1", "proxy_user": "u", "proxy_password": "pw" })).unwrap();
    save(&paths, &json!({ "proxy_url": "" , "proxy_user": "u", "no_proxy": "a"})).unwrap();
    assert!(!dir.join("proxy-password.txt").exists());
    assert_eq!(status(&paths)["proxy_user"], "");
    // a damaged network.json means "no proxy", not a crash
    std::fs::write(dir.join("network.json"), "{ not json").unwrap();
    reset_for_test();
    init(&paths);
    assert_eq!(status(&paths)["proxy_url"], "");
    reset_for_test();
    let _ = std::fs::remove_dir_all(dir);
}

// ------------------------------------------------------------------------------------------------ the proxy in use

/// A fake proxy: answers every request with 200 `via-proxy` and records the head of each one.
async fn fake_proxy() -> (u16, Arc<Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut c, _)) = l.accept().await else { return };
            let s = s.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = c.read(&mut buf).await.unwrap_or(0);
                s.lock().unwrap().push(String::from_utf8_lossy(&buf[..n]).to_string());
                let _ = c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nvia-proxy").await;
            });
        }
    });
    (port, seen)
}

/// A fake server answering `status` to every request.
async fn fake_site(status: u16) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        loop {
            let Ok((mut c, _)) = l.accept().await else { return };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let _ = c.read(&mut buf).await;
                let _ = c.write_all(format!("HTTP/1.1 {status} X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes()).await;
            });
        }
    });
    port
}

#[tokio::test]
async fn downloads_go_through_the_proxy_with_its_credentials_and_skip_it_for_the_no_proxy_list() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (pport, seen) = fake_proxy().await;
    let dir = temp("proxy");
    let paths = paths_in(&dir);
    // clients made BEFORE the setting must follow it (the Settings page changes it while the program runs)
    let downloads = crate::download::Downloads::new();
    save(&paths, &json!({ "proxy_url": format!("http://127.0.0.1:{pport}"), "proxy_user": "ana", "proxy_password": "pw", "no_proxy": "127.0.0.1,localhost" })).unwrap();
    let r = downloads.http().get("http://models.buriti-test.invalid:8080/file.gguf").send().await.expect("through the proxy");
    assert_eq!((r.status().as_u16(), r.text().await.unwrap().as_str()), (200, "via-proxy"));
    {
        let heads = seen.lock().unwrap();
        assert_eq!(heads.len(), 1);
        assert!(heads[0].starts_with("GET http://models.buriti-test.invalid:8080/file.gguf HTTP/1.1"), "{}", heads[0]);
        // base64("ana:pw")
        assert!(heads[0].to_ascii_lowercase().contains("proxy-authorization: basic yw5honb3"), "{}", heads[0]);
    }
    // the Hugging Face client and the plain builder helper too
    let r = crate::hf::client().get("http://hf.buriti-test.invalid:8080/").send().await;
    assert!(r.is_ok() || r.is_err()); // the redirect policy is not the point; only that it was sent to the proxy
    assert!(seen.lock().unwrap().len() >= 2, "the Hugging Face client uses the proxy");
    // the list: a listed host does NOT go through the proxy (it fails by itself: there is no such host)
    save(&paths, &json!({ "proxy_url": format!("http://127.0.0.1:{pport}"), "no_proxy": "127.0.0.1,localhost,.buriti-test.invalid" })).unwrap();
    let before = seen.lock().unwrap().len();
    let e = downloads.http().get("http://models.buriti-test.invalid:8080/file.gguf").send().await.expect_err("direct, no such host");
    assert_eq!(classify(&chain_of(&e), e.is_timeout()), "dns", "{e:?}");
    assert_eq!(seen.lock().unwrap().len(), before, "the proxy was not asked");
    // loopback is in the list, so a local server is reached directly
    let site = fake_site(200).await;
    assert_eq!(downloads.http().get(format!("http://127.0.0.1:{site}/")).send().await.unwrap().status().as_u16(), 200);
    assert_eq!(seen.lock().unwrap().len(), before);
    // turned off: direct again
    save(&paths, &json!({ "proxy_url": "" })).unwrap();
    let e = downloads.http().get("http://models.buriti-test.invalid:8080/").send().await.expect_err("direct");
    assert_eq!(classify(&chain_of(&e), false), "dns");
    reset_for_test();
    let _ = std::fs::remove_dir_all(dir);
}

// ------------------------------------------------------------------------------------------------ the connection test

#[test]
fn failures_are_told_apart() {
    for (text, timed_out, want) in [
        ("error sending request: client error (Connect): invalid peer certificate: UnknownIssuer", false, "certificate"),
        ("invalid peer certificate: NotValidForName", false, "certificate"),
        ("received fatal alert: certificate unknown", false, "certificate"),
        ("error sending request: client error (Connect): proxy authentication required (407)", false, "proxy"),
        ("error sending request: client error (Connect): dns error: failed to lookup address information: No such host is known.", false, "dns"),
        ("dns error: Temporary failure in name resolution", false, "dns"),
        ("error sending request: client error (Connect): tcp connect error: No connection could be made because the target machine actively refused it. (os error 10061)", false, "blocked"),
        ("client error (Connect): tcp connect error: Connection refused (os error 111)", false, "blocked"),
        ("error sending request: unsuccessful tunnel", false, "blocked"),
        ("connection closed before message completed", false, "blocked"),
        ("operation timed out", false, "timeout"),
        ("anything", true, "timeout"),
        ("something strange", false, "other"),
    ] {
        assert_eq!(classify(text, timed_out), want, "{text}");
    }
    // the certificate wins over a proxy that is named in the same text
    assert_eq!(classify("proxy: invalid peer certificate: UnknownIssuer", false), "certificate");
}

#[tokio::test]
async fn the_test_button_says_what_failed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_for_test();
    let ok = fake_site(200).await;
    let blocked = fake_site(403).await;
    let auth = fake_site(407).await;
    let closed = {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        l.local_addr().unwrap().port()
    };
    let url = |p: u16| format!("http://127.0.0.1:{p}/");
    let r = test_targets(&[&url(ok), &url(blocked), &url(auth), &url(closed), "http://buriti-test.invalid:9/"]).await;
    let kinds: Vec<&str> = r.iter().map(|x| x["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["ok", "blocked", "proxy", "blocked", "dns"], "{r:?}");
    assert_eq!(r[0]["ok"], true);
    assert_eq!(r[0]["message"], Value::Null);
    assert_eq!(r[0]["status"], 200);
    assert_eq!(r[1]["status"], 403);
    assert_eq!(code(r[1]["message"].as_str().unwrap()), "err_net_blocked");
    assert_eq!(code(r[2]["message"].as_str().unwrap()), "err_net_proxy");
    assert_eq!(code(r[4]["message"].as_str().unwrap()), "err_net_dns");
    // every message carries its English text for clients without the translations
    assert!(crate::errcode::english(r[4]["message"].as_str().unwrap()).contains("could not be resolved"));

    // a proxy that cannot be reached is ONE answer about the proxy, not one failure per site
    let dir = temp("testproxy");
    save(&paths_in(&dir), &json!({ "proxy_url": format!("http://127.0.0.1:{closed}"), "no_proxy": "127.0.0.1,localhost" })).unwrap();
    let r = test_targets(&[&url(ok), &url(ok)]).await;
    assert_eq!(r.len(), 1, "{r:?}");
    assert_eq!((r[0]["kind"].as_str(), r[0]["ok"].as_bool()), (Some("proxy"), Some(false)));
    assert_eq!(code(r[0]["message"].as_str().unwrap()), "err_net_proxy");
    // a proxy that answers lets the test run
    let (pport, _) = fake_proxy().await;
    save(&paths_in(&dir), &json!({ "proxy_url": format!("http://127.0.0.1:{pport}"), "no_proxy": "127.0.0.1,localhost" })).unwrap();
    let r = test_targets(&[&url(ok)]).await;
    assert_eq!(r[0]["kind"], "ok", "{r:?}");
    reset_for_test();
    let _ = std::fs::remove_dir_all(dir);
}
