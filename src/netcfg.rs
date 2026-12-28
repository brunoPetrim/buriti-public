//! Network options for the clients that download (D138): extra trusted certificates, an HTTP proxy, and a connection test.
//!
//! Why: on a company computer the network may inspect TLS with the company's own root certificate (every download then fails
//! with a certificate error, because `reqwest` + `rustls-tls` trusts only the bundled list), or may force the traffic
//! through a proxy.
//! - `BURITI_CA_FILE`: a PEM file (one or more certificates) ADDED to the bundled list. Read at start. It is not editable
//!   from the web on purpose (like `BURITI_ENGINE`: a page must not be able to widen what the program trusts).
//! - The proxy (address, user, password, `NO_PROXY` list) lives in `network.json` (without the password) and the password in
//!   `proxy-password.txt` in the user profile, next to the history key and the API key (plain text, like the API key: kept
//!   out of the folder that can be copied around, not encrypted). The password is never sent back to the page.
//! - Only the clients that download use it (`apply`): the models, the llama.cpp and CUDA packages, the Whisper package and
//!   models, Hugging Face. The clients that talk to the local servers on 127.0.0.1 never do.
//! - The Cargo feature `system-certs` (off by default) also trusts the operating system's store (`reqwest/rustls-tls-native-roots`;
//!   in reqwest 0.12 the built-in webpki list, the native store and `add_root_certificate` all go into the same store).

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        RwLock,
    },
    time::Duration,
};

use axum::{extract::State, http::StatusCode, routing::get, Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{config::Paths, errcode::coded, server::Shared};

pub const CA_ENV: &str = "BURITI_CA_FILE";
/// A bundle of every root a system trusts is about 200 KB; more than this is not a certificate file.
const CA_MAX_BYTES: u64 = 4 << 20;
const MAX_NO_PROXY: usize = 1000;
const MAX_CREDENTIAL: usize = 500;

/// What the user can set (`network.json`). The password is NOT here.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct NetSettings {
    /// `http://host:port` or `https://host:port`; empty = no Buriti proxy (the usual proxy variables still apply)
    pub proxy_url: String,
    pub proxy_user: String,
    /// comma-separated hosts, domains (`.corp.example`), IPs or CIDR ranges that skip the proxy
    pub no_proxy: String,
}

struct Active {
    s: NetSettings,
    password: String,
    ca: Vec<reqwest::Certificate>,
    /// the file named by `BURITI_CA_FILE` and the error that stopped it from loading, if any
    ca_file: Option<PathBuf>,
    ca_error: Option<String>,
}

static ACTIVE: RwLock<Option<Active>> = RwLock::new(None);
/// Bumped at every change: a client built before it is rebuilt before its next use.
static GENERATION: AtomicU64 = AtomicU64::new(1);

pub fn generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

// ---------------------------------------------------------------------------------------------------- validation

fn bad_proxy(en: &str) -> String {
    coded("err_proxy_url", &[], en)
}

/// A proxy address as saved: `scheme://host[:port]`. Empty stays empty. Only `http` and `https` (SOCKS is not compiled in),
/// no user or password inside the address (they have their own fields, so that the address can be shown and logged).
pub fn validate_proxy_url(input: &str) -> Result<String, String> {
    let s = input.trim();
    if s.is_empty() {
        return Ok(String::new());
    }
    if s.len() > 300 || s.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(bad_proxy("Invalid proxy address. Use http://host:port or https://host:port."));
    }
    let url = reqwest::Url::parse(s).map_err(|_| bad_proxy("Invalid proxy address. Use http://host:port or https://host:port."))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(bad_proxy("The proxy address must start with http:// or https:// (SOCKS proxies are not supported)."));
    }
    if url.host_str().is_none_or(str::is_empty) {
        return Err(bad_proxy("The proxy address has no host. Use http://host:port or https://host:port."));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(coded("err_proxy_userinfo", &[], "Do not put the user and password inside the proxy address: type them in their own fields."));
    }
    if !matches!(url.path(), "" | "/") || url.query().is_some() || url.fragment().is_some() {
        return Err(bad_proxy("The proxy address must be only the scheme, the host and the port (no path)."));
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

/// The `NO_PROXY` list: comma-separated, one line, bounded. Spaces around the items are removed.
pub fn validate_no_proxy(input: &str) -> Result<String, String> {
    let items: Vec<&str> = input.split(',').map(str::trim).filter(|i| !i.is_empty()).collect();
    let joined = items.join(",");
    if joined.len() > MAX_NO_PROXY || joined.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(coded("err_no_proxy_invalid", &[], "Invalid NO_PROXY list: use hosts, domains or addresses separated by commas, without spaces."));
    }
    Ok(joined)
}

fn validate_credential(s: &str) -> Result<(), String> {
    if s.chars().count() > MAX_CREDENTIAL || s.chars().any(|c| c.is_control()) {
        return Err(coded("err_proxy_credentials", &[], "The proxy user or password is too long or has control characters."));
    }
    Ok(())
}

impl NetSettings {
    /// Validated and normalised; nothing is trusted from the page.
    pub fn sanitize(mut self) -> Result<Self, String> {
        self.proxy_url = validate_proxy_url(&self.proxy_url)?;
        self.no_proxy = validate_no_proxy(&self.no_proxy)?;
        self.proxy_user = self.proxy_user.trim().to_string();
        validate_credential(&self.proxy_user)?;
        if self.proxy_url.is_empty() {
            // the credentials and the list mean nothing without a proxy
            self.proxy_user.clear();
        }
        Ok(self)
    }
}

// ---------------------------------------------------------------------------------------------------- certificates

/// The certificates of a PEM file (`BURITI_CA_FILE`). A file that cannot be read, has no certificate or is not valid PEM is
/// an error with a code (the interface shows it in Settings); nothing is half-loaded.
pub fn load_ca(path: &Path) -> Result<Vec<reqwest::Certificate>, String> {
    let shown = path.display().to_string();
    let meta = std::fs::metadata(path).map_err(|e| coded("err_ca_read", &[&shown, &e.to_string()], format!("Could not read the certificate file {shown}: {e}")))?;
    if !meta.is_file() || meta.len() > CA_MAX_BYTES {
        return Err(coded("err_ca_invalid", &[&shown], format!("{shown} is not a PEM certificate file.")));
    }
    let bytes = std::fs::read(path).map_err(|e| coded("err_ca_read", &[&shown, &e.to_string()], format!("Could not read the certificate file {shown}: {e}")))?;
    parse_pem(&bytes, &shown)
}

pub fn parse_pem(bytes: &[u8], shown: &str) -> Result<Vec<reqwest::Certificate>, String> {
    let invalid = || coded("err_ca_invalid", &[shown], format!("{shown} is not a PEM certificate file."));
    let certs = reqwest::Certificate::from_pem_bundle(bytes).map_err(|_| invalid())?;
    if certs.is_empty() {
        return Err(coded("err_ca_empty", &[shown], format!("No certificate was found in {shown} (a PEM file has -----BEGIN CERTIFICATE----- blocks).")));
    }
    // the PEM text can be well formed with something that is not a certificate inside: only building a client says so
    let mut b = reqwest::Client::builder();
    for c in &certs {
        b = b.add_root_certificate(c.clone());
    }
    b.build().map_err(|_| invalid())?;
    Ok(certs)
}

fn env_ca_file() -> Option<PathBuf> {
    let v = std::env::var(CA_ENV).ok()?;
    let v = v.trim().trim_matches('"');
    (!v.is_empty()).then(|| PathBuf::from(v))
}

// ---------------------------------------------------------------------------------------------------- files

fn settings_file(paths: &Paths) -> PathBuf {
    paths.home.join("network.json")
}

/// The proxy password: in the user profile next to the history key (tests keep it in the temporary folder).
fn secret_file(paths: &Paths) -> PathBuf {
    if cfg!(test) {
        paths.home.join("proxy-password.txt")
    } else {
        paths.key_file().with_file_name("proxy-password.txt")
    }
}

fn load_settings(paths: &Paths) -> NetSettings {
    match std::fs::read_to_string(settings_file(paths)) {
        Ok(t) => serde_json::from_str::<NetSettings>(&t).ok().and_then(|s| s.sanitize().ok()).unwrap_or_else(|| {
            eprintln!("[net] network.json is not valid; the proxy is off");
            NetSettings::default()
        }),
        Err(_) => NetSettings::default(),
    }
}

fn load_password(paths: &Paths) -> String {
    std::fs::read_to_string(secret_file(paths)).map(|s| s.trim_end_matches(['\r', '\n']).to_string()).unwrap_or_default()
}

fn write_secret(file: &Path, secret: &str) -> Result<(), String> {
    if secret.is_empty() {
        return match std::fs::remove_file(file) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(coded("err_net_save", &[&e.to_string()], format!("Could not save the network settings: {e}"))),
        };
    }
    let io = |e: std::io::Error| coded("err_net_save", &[&e.to_string()], format!("Could not save the network settings: {e}"));
    crate::config::write_private(file, secret.as_bytes()).map_err(io)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------------- state

fn build_active(paths: &Paths) -> Active {
    let (ca_file, mut ca, mut ca_error) = (env_ca_file(), Vec::new(), None);
    if let Some(f) = &ca_file {
        match load_ca(f) {
            Ok(c) => ca = c,
            Err(e) => {
                eprintln!("[net] {CA_ENV}: {}", crate::errcode::english(&e));
                ca_error = Some(e);
            }
        }
    }
    Active { s: load_settings(paths), password: load_password(paths), ca, ca_file, ca_error }
}

/// Reads `BURITI_CA_FILE`, `network.json` and the password; call once at start (clients built before it are rebuilt).
pub fn init(paths: &Paths) {
    set_active(build_active(paths));
}

fn set_active(a: Active) {
    *ACTIVE.write().unwrap_or_else(|e| e.into_inner()) = Some(a);
    GENERATION.fetch_add(1, Ordering::SeqCst);
}

/// Tests that change the network options share the process: they take this lock and restore the defaults at the end.
#[cfg(test)]
pub static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Back to the defaults (tests).
#[cfg(test)]
pub fn reset_for_test() {
    *ACTIVE.write().unwrap_or_else(|e| e.into_inner()) = None;
    GENERATION.fetch_add(1, Ordering::SeqCst);
}

fn proxy_of(s: &NetSettings, password: &str) -> Option<reqwest::Proxy> {
    if s.proxy_url.is_empty() {
        return None;
    }
    let mut p = reqwest::Proxy::all(&s.proxy_url).ok()?;
    if !s.proxy_user.is_empty() {
        p = p.basic_auth(&s.proxy_user, password);
    }
    Some(p.no_proxy(reqwest::NoProxy::from_string(&s.no_proxy)))
}

fn apply_with(a: &Active, mut b: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    for c in &a.ca {
        b = b.add_root_certificate(c.clone());
    }
    if let Some(p) = proxy_of(&a.s, &a.password) {
        b = b.proxy(p);
    }
    b
}

/// Adds what the user configured (extra certificates, proxy) to a builder of a client that DOWNLOADS. Never use it for the
/// clients that talk to the local servers.
pub fn apply(b: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    match ACTIVE.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        Some(a) => apply_with(a, b),
        None => b,
    }
}

/// Builds a downloading client from `make` with the network options; if that cannot be built (for example the system store
/// could not be read), the plain client is used and the reason is logged: a download is never made impossible by this.
/// In the unit tests every `#[tokio::test]` has its own runtime while the clients are cached for the whole process: a pooled connection
/// that was opened in a test whose runtime has already ended is dead, and the next test that reuses it fails with `error sending request
/// ... client error (SendRequest)` (seen once in CI, Linux x86-64, `the_lookup_offers_choices_with_split_models_counted_once`). No idle
/// connection is kept in tests. The program has one runtime, so nothing changes there.
fn test_pool(b: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    #[cfg(test)]
    {
        b.pool_max_idle_per_host(0)
    }
    #[cfg(not(test))]
    {
        b
    }
}

pub fn client(make: impl Fn() -> reqwest::ClientBuilder) -> reqwest::Client {
    match test_pool(apply(make())).build() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[net] the network options could not be applied ({e}); using the plain client");
            make().build().expect("http client")
        }
    }
}

// ---------------------------------------------------------------------------------------------------- the connection test

/// Does the Buriti proxy of the settings carry a request to `host`? (`NO_PROXY` items: `*`, a host, a domain with or without a
/// leading dot or `*.`; IP ranges (CIDR) are not matched here, so such a host counts as proxied.) The proxy variables of the
/// environment are not looked at: this is only used to tell a dead proxy from a blocked site in an error.
pub fn proxy_applies(host: &str) -> bool {
    let guard = ACTIVE.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = guard.as_ref() else { return false };
    if a.s.proxy_url.is_empty() {
        return false;
    }
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    !a.s.no_proxy.split(',').map(|i| i.trim().to_ascii_lowercase()).filter(|i| !i.is_empty()).any(|i| {
        let d = i.trim_start_matches("*.").trim_start_matches('.');
        i == "*" || h == d || h.ends_with(&format!(".{d}"))
    })
}

/// Tests: use this proxy setting (no password) as the active one.
#[cfg(test)]
pub fn set_proxy_for_test(proxy_url: &str, no_proxy: &str) {
    set_active(Active { s: NetSettings { proxy_url: proxy_url.into(), proxy_user: String::new(), no_proxy: no_proxy.into() }, password: String::new(), ca: Vec::new(), ca_file: None, ca_error: None });
}

/// What the test says about one failure.
pub fn classify(chain: &str, timed_out: bool) -> &'static str {
    let t = chain.to_ascii_lowercase();
    let any = |words: &[&str]| words.iter().any(|w| t.contains(w));
    if any(&["certificate", "unknownissuer", "unknown issuer", "self signed", "self-signed", "notvalidforname", "invalid peer", "badsignature", "local issuer"]) {
        "certificate"
    } else if any(&["proxy", " 407"]) {
        "proxy"
    } else if any(&["dns error", "failed to lookup", "name or service not known", "no such host", "nodename nor servname", "temporary failure in name resolution", "no address associated"]) {
        "dns"
    } else if timed_out || any(&["timed out", "timeout"]) {
        "timeout"
    } else if any(&["unsuccessful tunnel", "tunnel", "connection refused", "connection reset", "forcibly closed", "actively refused", "closed before", "broken pipe", "unexpected eof", "connection refused or reset"]) {
        "blocked"
    } else {
        "other"
    }
}

fn explain(kind: &str, detail: &str) -> Option<String> {
    Some(match kind {
        "certificate" => coded("err_net_certificate", &[detail], format!("The site's certificate was not accepted ({detail}). A company network that inspects HTTPS needs its root certificate: set {CA_ENV} to a PEM file with it (see Help).")),
        "proxy" => coded("err_net_proxy", &[detail], format!("The proxy did not work; check its address, user and password ({detail}).")),
        "dns" => coded("err_net_dns", &[detail], format!("The address could not be resolved ({detail}). Check the internet connection and the DNS.")),
        "blocked" => coded("err_net_blocked", &[detail], format!("The connection was refused or cut. This domain is probably blocked by a firewall or the proxy ({detail}).")),
        "timeout" => coded("err_net_timeout", &[detail], format!("The connection timed out ({detail}).")),
        "other" => coded("err_net_other", &[detail], format!("The connection failed ({detail}).")),
        _ => return None,
    })
}

pub(crate) fn chain_of(e: &reqwest::Error) -> String {
    let mut out = e.to_string();
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        out.push_str(": ");
        out.push_str(&s.to_string());
        // the operating system's own text is in the user's language (Windows says it in Portuguese): the kind of the
        // io error is what can be relied on, so it is added in English for `classify`
        if let Some(io) = s.downcast_ref::<std::io::Error>() {
            use std::io::ErrorKind::*;
            match io.kind() {
                ConnectionRefused | ConnectionReset | ConnectionAborted | BrokenPipe | UnexpectedEof => out.push_str(" [connection refused or reset]"),
                TimedOut => out.push_str(" [timed out]"),
                _ => {}
            }
        }
        src = s.source();
    }
    out
}

/// The result of one target of the test: `{ target, ok, kind, status, message }` (`message` is a coded error when not ok).
fn outcome(target: &str, kind: &str, status: Option<u16>, detail: &str) -> Value {
    json!({ "target": target, "ok": kind == "ok", "kind": kind, "status": status, "message": explain(kind, detail) })
}

/// TCP connection to the proxy itself (the test says "proxy" when that already fails).
async fn proxy_reachable(url: &str) -> Result<(), String> {
    let u = reqwest::Url::parse(url).map_err(|e| e.to_string())?;
    let host = u.host_str().ok_or("no host")?.trim_matches(['[', ']']).to_string();
    let port = u.port_or_known_default().unwrap_or(80);
    match tokio::time::timeout(Duration::from_secs(6), tokio::net::TcpStream::connect((host.as_str(), port))).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) => Err(format!("{host}:{port}: {e}")),
        Err(_) => Err(format!("{host}:{port}: timed out")),
    }
}


/// Tests the connection to each target with the ACTIVE options (the saved ones). A proxy that cannot be reached is reported
/// once (the targets are not tried through it).
pub async fn test_targets(targets: &[&str]) -> Vec<Value> {
    let proxy = ACTIVE.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|a| a.s.proxy_url.clone()).filter(|p| !p.is_empty());
    if let Some(p) = &proxy {
        if let Err(e) = proxy_reachable(p).await {
            return vec![outcome(p, "proxy", None, &e)];
        }
    }
    let http = client(|| reqwest::Client::builder().user_agent("buriti").connect_timeout(Duration::from_secs(10)).timeout(Duration::from_secs(20)).redirect(reqwest::redirect::Policy::limited(3)));
    let mut out = Vec::new();
    for t in targets {
        out.push(match http.head(*t).send().await {
            Ok(r) => {
                let s = r.status().as_u16();
                match s {
                    407 => outcome(t, "proxy", Some(s), "HTTP 407, proxy authentication required"),
                    403 | 451 => outcome(t, "blocked", Some(s), &format!("HTTP {s}")),
                    _ => outcome(t, "ok", Some(s), ""),
                }
            }
            Err(e) => {
                let chain = chain_of(&e);
                outcome(t, classify(&chain, e.is_timeout()), None, &chain)
            }
        });
    }
    out
}

// ---------------------------------------------------------------------------------------------------- routes

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/network", get(get_network).put(put_network)).route("/network/test", axum::routing::post(post_test))
}

/// What the Settings screen shows. Never the password: only whether one is saved.
pub fn status(paths: &Paths) -> Value {
    let guard = ACTIVE.read().unwrap_or_else(|e| e.into_inner());
    let (s, has_password, ca) = match guard.as_ref() {
        Some(a) => (a.s.clone(), !a.password.is_empty(), json!({ "env": CA_ENV, "file": a.ca_file.as_ref().map(|f| f.display().to_string()), "count": a.ca.len(), "error": a.ca_error })),
        None => (load_settings(paths), !load_password(paths).is_empty(), json!({ "env": CA_ENV, "file": Value::Null, "count": 0, "error": Value::Null })),
    };
    json!({ "proxy_url": s.proxy_url, "proxy_user": s.proxy_user, "no_proxy": s.no_proxy, "has_password": has_password, "ca": ca, "system_certs": cfg!(feature = "system-certs"), "hosts": crate::netfail::hosts_json() })
}

async fn get_network(State(st): State<Shared>) -> Json<Value> {
    Json(status(&st.paths))
}

#[derive(Deserialize)]
struct PutBody {
    #[serde(flatten)]
    settings: NetSettings,
    /// absent = keep the saved one, empty = remove it, anything else = the new password
    proxy_password: Option<String>,
}

/// Validates, saves and applies the options. Nothing is saved when any field is refused.
pub fn save(paths: &Paths, body: &Value) -> Result<(), String> {
    let b: PutBody = serde_json::from_value(body.clone()).map_err(|e| coded("err_net_save", &[&e.to_string()], format!("Could not save the network settings: {e}")))?;
    let settings = b.settings.sanitize()?;
    let password = match b.proxy_password {
        Some(p) => {
            validate_credential(&p)?;
            if settings.proxy_url.is_empty() { String::new() } else { p }
        }
        None if settings.proxy_url.is_empty() => String::new(),
        None => load_password(paths),
    };
    let io = |e: std::io::Error| coded("err_net_save", &[&e.to_string()], format!("Could not save the network settings: {e}"));
    std::fs::create_dir_all(&paths.home).map_err(io)?;
    write_secret(&secret_file(paths), &password)?;
    crate::fsafe::write_atomic_with(&settings_file(paths), &serde_json::to_vec_pretty(&settings).unwrap_or_default(), true).map_err(io)?;
    init(paths);
    Ok(())
}

async fn put_network(State(st): State<Shared>, Json(body): Json<Value>) -> Result<Json<Value>, ApiErr> {
    let paths = st.paths.clone();
    let r = tokio::task::spawn_blocking(move || save(&paths, &body).map(|()| status(&paths))).await;
    match r {
        Ok(Ok(v)) => Ok(Json(v)),
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, e)),
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

async fn post_test() -> Json<Value> {
    Json(json!({ "results": test_targets(&crate::netfail::probe_urls()).await }))
}

#[cfg(test)]
#[path = "netcfg_tests.rs"]
mod tests;
