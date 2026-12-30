//! D147: WHICH host failed and WHAT KIND of failure, for every download path, and THE list of hosts Buriti contacts.
//!
//! Why: on a company computer a download failed with "network failure: error sending request..." and nobody could tell a
//! blocked domain from a certificate problem from a wrong proxy. The kinds are those of the connection test (D138,
//! `netcfg::classify`); here they become coded errors that name the host and say what to do about it in one line.
//!
//! `HOSTS` is the ONLY place that lists the sites. `hf::host_allowed` (what a redirect may reach), the connection test
//! (`probe_urls`), the hint of every failure (`allow_list`) and the list shown in Settings and Help all read it. A test
//! walks every URL of the catalogs and of the release channels and fails when one is not covered.

use reqwest::header::{HeaderMap, CONTENT_TYPE};
use serde_json::{json, Value};

use crate::{errcode::coded, netcfg};

/// One site (or one family of sites) Buriti downloads from.
pub struct Host {
    pub host: &'static str,
    /// the subdomains are included too (`*.huggingface.co`)
    pub subdomains: bool,
    /// `"hf"` (Hugging Face: the redirect allowlist of `hf.rs`) or `"github"`
    pub group: &'static str,
    /// the key of the web text that says what it is for (`net_h_*`)
    pub why_key: &'static str,
    /// the same in English, for the documentation and for clients without the translations
    pub why: &'static str,
    /// a URL the connection test (Settings > Network) tries, when this host is a good one to try
    pub probe: Option<&'static str>,
    /// false = not written anywhere in the code: it is what the servers of this site do (redirects)
    pub in_code: bool,
}

pub const HOSTS: &[Host] = &[
    Host { host: "huggingface.co", subdomains: true, group: "hf", why_key: "net_h_hf", why: "models, Whisper models, models added by address, MLX model folders, and the file lists (also cdn-lfs.huggingface.co)", probe: Some("https://huggingface.co/"), in_code: true },
    Host { host: "hf.co", subdomains: true, group: "hf", why_key: "net_h_hfcdn", why: "where Hugging Face redirects the file downloads (for example cdn-lfs.hf.co, us.aws.cdn.hf.co, cas-bridge.xethub.hf.co)", probe: None, in_code: true },
    Host { host: "api.github.com", subdomains: false, group: "github", why_key: "net_h_api", why: "the release lists of llama.cpp (engine and CUDA package) and of whisper.cpp, with the SHA-256 of each file", probe: Some("https://api.github.com/"), in_code: true },
    Host { host: "github.com", subdomains: false, group: "github", why_key: "net_h_gh", why: "the download links of the llama.cpp and whisper.cpp packages", probe: None, in_code: true },
    Host { host: "githubusercontent.com", subdomains: true, group: "github", why_key: "net_h_ghcdn", why: "where GitHub redirects the package downloads (objects.githubusercontent.com, release-assets.githubusercontent.com), and the word lists of the Chinese voice (raw.githubusercontent.com)", probe: None, in_code: true },
];

fn covers(h: &Host, host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    host == h.host || (h.subdomains && host.strip_suffix(h.host).is_some_and(|p| p.ends_with('.')))
}

/// May a redirect of the Hugging Face downloads go to `host`? (`hf::host_allowed` is this.)
pub fn hf_host(host: &str) -> bool {
    HOSTS.iter().any(|h| h.group == "hf" && covers(h, host))
}

/// Is `host` one of the sites Buriti is documented to contact?
pub fn known_host(host: &str) -> bool {
    HOSTS.iter().any(|h| covers(h, host))
}

/// The URLs the connection test tries.
pub fn probe_urls() -> Vec<&'static str> {
    HOSTS.iter().filter_map(|h| h.probe).collect()
}

/// The host names for the hint of a failure and for IT: `huggingface.co, hf.co, api.github.com, ...` (subdomains included).
pub fn allow_list() -> String {
    HOSTS.iter().map(|h| h.host).collect::<Vec<_>>().join(", ")
}

/// `[{ host, subdomains, why_key, why, in_code }]` for Settings and for the offline kit.
pub fn hosts_json() -> Value {
    Value::Array(HOSTS.iter().map(|h| json!({ "host": h.host, "subdomains": h.subdomains, "why_key": h.why_key, "why": h.why, "in_code": h.in_code })).collect())
}

/// The host of a URL ("" when it has none).
pub fn host_of(url: &str) -> String {
    reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_string)).unwrap_or_default()
}

const DETAIL_MAX: usize = 240;

fn short(s: &str) -> String {
    let t: String = s.chars().take(DETAIL_MAX).collect();
    if s.chars().count() > DETAIL_MAX { format!("{t}...") } else { t }
}

/// The coded error of one kind of failure (`netcfg::classify` words) for `host`. Args: host, detail, the hosts to allow.
pub fn failure(kind: &str, host: &str, detail: &str) -> String {
    let (d, allow) = (short(detail), allow_list());
    let a = [host, d.as_str(), allow.as_str()];
    match kind {
        "certificate" => coded("err_dl_certificate", &a, format!("Could not connect to {host}: its certificate was not accepted ({d}). A company network that inspects HTTPS may need its certificate: see BURITI_CA_FILE in Help.")),
        "proxy" => coded("err_dl_proxy", &a, format!("Could not connect to {host}: the proxy did not work ({d}). Check the proxy setting (Settings > Network).")),
        "dns" => coded("err_dl_dns", &a, format!("Could not connect to {host}: the name could not be resolved ({d}). Check the connection and the DNS; on a company network ask IT to allow {allow}.")),
        "blocked" => coded("err_dl_blocked", &a, format!("Could not connect to {host}: the connection was refused or cut, or the site is blocked ({d}). On a company network ask IT to allow {allow}.")),
        "timeout" => coded("err_dl_timeout", &a, format!("Could not connect to {host}: the connection timed out ({d}). The network may be slow or filtering this site; ask IT to allow {allow}, or check the proxy.")),
        _ => coded("err_dl_other", &a, format!("The download from {host} failed ({d}).")),
    }
}

/// Seconds without an answer or a chunk after which a download is called stalled (the client's own read timeout is 60 s; this
/// is a second guard that does not depend on the HTTP library: a download once sat at 0 bytes for over 9 minutes, D165).
pub const STALL_SECS: u64 = 90;

/// Runs one step of a download (the request, or the wait for the next chunk) with the stall guard.
pub async fn within<T>(url: &str, f: impl std::future::Future<Output = T>) -> Result<T, String> {
    within_secs(url, STALL_SECS, f).await
}

pub async fn within_secs<T>(url: &str, secs: u64, f: impl std::future::Future<Output = T>) -> Result<T, String> {
    tokio::time::timeout(std::time::Duration::from_secs(secs), f)
        .await
        .map_err(|_| failure("timeout", &host_of(url), &format!("nothing received for {secs} s")))
}

/// Pure part of `from_reqwest`: the error text chain of a failed request and whether it was a timeout.
pub fn from_chain(host: &str, chain: &str, timed_out: bool) -> String {
    let mut kind = netcfg::classify(chain, timed_out);
    // With a Buriti proxy that carries this host, a connection REFUSED or reset is the proxy that is not listening (the error
    // chain never says "proxy"). A failed tunnel ("unsuccessful tunnel") is the proxy refusing the site: still "blocked".
    let t = chain.to_ascii_lowercase();
    if kind == "blocked" && !t.contains("tunnel") && t.contains("connection refused") && (t.contains("connect error") || t.contains("client error (connect)")) && netcfg::proxy_applies(host) {
        kind = "proxy";
    }
    failure(kind, host, chain)
}

/// A request that failed before an answer came (connect, TLS, proxy, DNS, timeout). A redirect refused by the allowlist is
/// its own error.
pub fn from_reqwest(url: &str, e: &reqwest::Error) -> String {
    if e.is_redirect() {
        return coded("err_hf_redirect", &[], "The download tried to go to an address that is not allowed; it was stopped.");
    }
    let host = e.url().and_then(|u| u.host_str().map(str::to_string)).filter(|h| !h.is_empty()).unwrap_or_else(|| host_of(url));
    from_chain(&host, &netcfg::chain_of(e), e.is_timeout())
}

/// An error while the body was coming. A timeout, a certificate or a proxy problem keeps its kind; a cut or a reset in the
/// middle of a file is a dropped connection, not a blocked site, and stays the generic network failure (the `.part` file is
/// kept and the next try continues).
pub fn from_stream(url: &str, e: &reqwest::Error) -> String {
    let coded_e = from_reqwest(url, e);
    match crate::errcode::code_of(&coded_e).as_deref() {
        Some("err_dl_blocked" | "err_dl_other") => coded("err_network", &[&e.to_string()], format!("network failure: {e}")),
        _ => coded_e,
    }
}

/// What an answer's status says about a blocked site: `Some(kind)` for a proxy that wants a login (407), a legal block
/// (451) and a 403 that is not an API answer (a JSON or XML 403 is the site refusing a request, and a GitHub rate limit
/// is not a block; the blocking pages of firewalls and proxies are HTML or have no type).
pub fn blocked_kind(status: u16, headers: &HeaderMap) -> Option<&'static str> {
    match status {
        407 => Some("proxy"),
        451 => Some("blocked"),
        403 => {
            let ct = headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
            let limited = headers.get("x-ratelimit-remaining").and_then(|v| v.to_str().ok()) == Some("0");
            (!limited && !ct.contains("json") && !ct.contains("xml")).then_some("blocked")
        }
        _ => None,
    }
}

/// The coded error of an answer that is a block, or `None`.
pub fn from_status(url: &str, status: u16, headers: &HeaderMap) -> Option<String> {
    blocked_kind(status, headers).map(|k| failure(k, &host_of(url), &format!("HTTP {status}")))
}

/// Passes the answer on unless it is a block (the callers go on with their own `error_for_status`).
pub fn screen(url: &str, resp: reqwest::Response) -> Result<reqwest::Response, String> {
    match from_status(url, resp.status().as_u16(), resp.headers()) {
        Some(e) => Err(e),
        None => Ok(resp),
    }
}

#[cfg(test)]
#[path = "netfail_tests.rs"]
mod tests;
