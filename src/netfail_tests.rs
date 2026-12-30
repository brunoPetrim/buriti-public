//! D147: the list of hosts (one place), the classification into coded errors and the block-page rules. Pure tests; the
//! paths that download are in `download/netfail_tests.rs` against loopback servers.

use reqwest::header::{HeaderMap, HeaderValue, CONTENT_TYPE};

use super::*;
use crate::errcode::{code_of, parse};

fn headers(ct: Option<&str>, extra: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    if let Some(c) = ct {
        h.insert(CONTENT_TYPE, HeaderValue::from_str(c).unwrap());
    }
    for (k, v) in extra {
        h.insert(*k, HeaderValue::from_static(v));
    }
    h
}

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

#[test]
fn every_url_of_the_program_is_on_the_one_list_of_hosts() {
    let mut urls: Vec<String> = vec![crate::download::RELEASES_URL.into(), crate::download::WHISPER_RELEASES_URL.into(), crate::download::WHISPER_URL_PREFIX.into(), crate::download::cuda::CUDA_RELEASES_URL.into(), crate::download::cuda::URL_PREFIX.into(), crate::hf::PUBLIC_BASE.into()];
    for e in crate::catalog::CATALOG {
        urls.push(e.url.into());
    }
    for m in crate::catalog::MMPROJ {
        urls.push(m.url.into());
    }
    for s in crate::catalog::SPLITS {
        urls.extend(s.parts.iter().map(|p| p.url.to_string()));
    }
    for m in crate::whisper::models::MODELS {
        urls.push(m.url.into());
    }
    for e in crate::catalog_mlx::MLX_CATALOG {
        urls.extend(e.files.iter().map(|f| f.url.to_string()));
    }
    for e in crate::audiogen_catalog::all() {
        urls.extend(e.files.iter().map(|f| f.url.to_string()));
    }
    assert!(urls.len() > 40);
    for u in &urls {
        let h = host_of(u);
        assert!(known_host(&h), "{u}: the host {h:?} is not in netfail::HOSTS (add it, so that IT is told to allow it)");
        assert!(u.starts_with("https://"), "{u}");
    }
    // the hosts really used by the code are exactly the ones marked as written in the code
    let used: std::collections::BTreeSet<String> = urls.iter().map(|u| host_of(u)).collect();
    assert_eq!(used.iter().map(String::as_str).collect::<Vec<_>>(), ["api.github.com", "github.com", "huggingface.co", "raw.githubusercontent.com"]);
    // every host of the list is written somewhere in the code (the last one since a72: the word lists of the Chinese voice)
    assert!(HOSTS.iter().all(|h| h.in_code));
}

#[test]
fn the_redirect_allowlist_and_the_probe_urls_come_from_the_list() {
    for ok in ["huggingface.co", "HuggingFace.co", "cdn-lfs.huggingface.co", "hf.co", "us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co"] {
        assert!(hf_host(ok), "{ok}");
        assert!(crate::hf::host_allowed(ok), "{ok}");
    }
    for bad in ["evilhuggingface.co", "huggingface.co.evil.com", "xhf.co", "hf.co.evil.net", "github.com", "api.github.com", "", "localhost"] {
        assert!(!hf_host(bad), "{bad}");
        assert!(!crate::hf::host_allowed(bad), "{bad}");
    }
    assert!(known_host("objects.githubusercontent.com") && known_host("release-assets.githubusercontent.com") && known_host("github.com"));
    assert!(!known_host("evilgithubusercontent.com") && !known_host("github.com.evil.net") && !known_host("example.com"));
    assert_eq!(probe_urls(), ["https://huggingface.co/", "https://api.github.com/"]);
    let a = allow_list();
    for h in HOSTS {
        assert!(a.contains(h.host), "{a}");
    }
    // the web text of every host exists and the JSON for the page carries what it needs
    let j = hosts_json();
    assert_eq!(j.as_array().unwrap().len(), HOSTS.len());
    assert!(j[0]["why_key"].as_str().unwrap().starts_with("net_h_"));
    assert_eq!(j[4]["in_code"], true, "the word lists of the Chinese voice come straight from it");
}

#[tokio::test]
async fn a_step_that_never_answers_is_cut_by_the_stall_guard() {
    // silent forever: cut after 1 s with the timeout code and the host (the outer 20 s is only so a broken guard fails, not hangs)
    let silent = std::future::pending::<u8>();
    let r = tokio::time::timeout(std::time::Duration::from_secs(20), within_secs("https://huggingface.co/x", 1, silent)).await.expect("the guard did not cut");
    let e = r.unwrap_err();
    assert_eq!(code(&e), "err_dl_timeout");
    assert_eq!(parse(&e).unwrap().1[0], "huggingface.co");
    // an answer in time passes through untouched
    assert_eq!(within_secs("https://huggingface.co/x", 5, async { 7u8 }).await.unwrap(), 7);
}

#[test]
fn a_proxy_that_is_not_listening_is_a_proxy_error_not_a_blocked_site() {
    let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let refused = "error sending request: client error (Connect): tcp connect error: Connection refused (os error 111) [connection refused or reset]";
    // no proxy set: the site itself refused
    crate::netcfg::reset_for_test();
    assert_eq!(code(&from_chain("huggingface.co", refused, false)), "err_dl_blocked");
    // a proxy set: the refusal is the proxy's
    crate::netcfg::set_proxy_for_test("http://127.0.0.1:9", "");
    assert_eq!(code(&from_chain("huggingface.co", refused, false)), "err_dl_proxy");
    // a host that skips the proxy: the refusal is the site's
    crate::netcfg::set_proxy_for_test("http://127.0.0.1:9", "huggingface.co,.corp.example");
    assert_eq!(code(&from_chain("huggingface.co", refused, false)), "err_dl_blocked");
    assert_eq!(code(&from_chain("a.corp.example", refused, false)), "err_dl_blocked");
    assert_eq!(code(&from_chain("github.com", refused, false)), "err_dl_proxy");
    // a refused tunnel is the proxy refusing the site: still a blocked site
    crate::netcfg::set_proxy_for_test("http://127.0.0.1:9", "");
    assert_eq!(code(&from_chain("huggingface.co", "unsuccessful tunnel: connection refused", false)), "err_dl_blocked");
    crate::netcfg::reset_for_test();
}

#[test]
fn each_kind_of_failure_gets_its_own_code_the_host_and_a_hint() {
    let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::netcfg::reset_for_test();
    for (chain, timed_out, want, hint) in [
        ("error sending request: client error (Connect): invalid peer certificate: UnknownIssuer", false, "err_dl_certificate", "BURITI_CA_FILE"),
        ("proxy authentication required", false, "err_dl_proxy", "proxy setting"),
        ("dns error: failed to lookup address information: Name or service not known", false, "err_dl_dns", "ask IT"),
        ("tcp connect error: Connection refused (os error 111) [connection refused or reset]", false, "err_dl_blocked", "ask IT"),
        ("unsuccessful tunnel", false, "err_dl_blocked", "ask IT"),
        ("operation timed out", false, "err_dl_timeout", "ask IT"),
        ("anything", true, "err_dl_timeout", "ask IT"),
        ("something strange", false, "err_dl_other", "failed"),
    ] {
        let e = from_chain("huggingface.co", chain, timed_out);
        assert_eq!(code(&e), want, "{chain}");
        let (_, args, en) = parse(&e).unwrap();
        assert_eq!(args[0], "huggingface.co", "{chain}");
        assert_eq!(args[2], allow_list());
        assert!(en.contains("huggingface.co") && en.to_lowercase().contains(&hint.to_lowercase()), "{chain}: {en}");
        assert!(!en.contains('\n'), "one line");
    }
    // the hint that names the sites to allow carries every site
    let en = crate::errcode::english(&from_chain("x.example", "dns error", false));
    for h in HOSTS {
        assert!(en.contains(h.host), "{en}");
    }
    // a very long detail is cut
    let long = from_chain("h", &"x".repeat(5000), false);
    assert!(long.len() < 1500, "{}", long.len());
}

#[test]
fn a_block_page_is_told_from_an_api_answer() {
    let html = headers(Some("text/html; charset=utf-8"), &[]);
    let none = headers(None, &[]);
    let json = headers(Some("application/json"), &[]);
    let xml = headers(Some("application/xml"), &[]);
    let limited = headers(Some("text/html"), &[("x-ratelimit-remaining", "0")]);
    assert_eq!(blocked_kind(403, &html), Some("blocked"));
    assert_eq!(blocked_kind(403, &none), Some("blocked"));
    assert_eq!(blocked_kind(403, &json), None, "an API refusal is not a block page");
    assert_eq!(blocked_kind(403, &xml), None, "an expired storage link answers XML");
    assert_eq!(blocked_kind(403, &limited), None, "a GitHub rate limit is not a block");
    assert_eq!(blocked_kind(451, &none), Some("blocked"));
    assert_eq!(blocked_kind(407, &html), Some("proxy"));
    for s in [200u16, 206, 301, 401, 404, 429, 500, 502] {
        assert_eq!(blocked_kind(s, &html), None, "{s}");
    }
    let e = from_status("https://huggingface.co/x", 403, &html).unwrap();
    assert_eq!(code(&e), "err_dl_blocked");
    assert!(crate::errcode::english(&e).contains("HTTP 403") && crate::errcode::english(&e).contains("huggingface.co"));
    assert_eq!(code(&from_status("https://api.github.com/x", 407, &none).unwrap()), "err_dl_proxy");
    assert!(from_status("https://api.github.com/x", 404, &none).is_none());
}

#[test]
fn the_host_of_a_url() {
    assert_eq!(host_of("https://huggingface.co/a/b?x=1"), "huggingface.co");
    assert_eq!(host_of("http://127.0.0.1:8080/x"), "127.0.0.1");
    assert_eq!(host_of("not a url"), "");
    assert_eq!(host_of(""), "");
}
