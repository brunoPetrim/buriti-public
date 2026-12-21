//! Access from other computers of the same private network (off by default, never remembered across starts).
//!
//! The normal server listens on 127.0.0.1 only and nothing here changes it. When the owner switches the network access on
//! (top bar button of the web page, loopback only), one extra listener is opened **on each private address of this
//! computer** (192.168.x.x, 10.x.x.x, 172.16-31.x.x, 169.254.x.x, 100.64-127.x.x), never on 0.0.0.0. Every request that comes
//! through it passes `gate` first:
//! - the peer must be a private address (a forwarded port from the Internet is refused);
//! - the `Host` header must be one of our own private addresses with the port (DNS rebinding: a name never matches);
//! - the page and its scripts are public inside the network, `/api/lan/pair` takes the PIN, `/api/lan/*` is loopback only;
//! - everything else needs a **paired session token** (web, CLI) or the API key (`/v1`, Ollama routes), exactly like on loopback.
//!   A paired token is swapped for the real session token and the `Host` is rewritten to loopback, so the existing guards
//!   (`server::guard`, `openai::guard`, `ollama`) decide as they always did.
//!
//! The PIN has 6 digits, is new at every switch-on and dies at switch-off; 5 wrong tries lock pairing for 30 s and 3 such
//! locks change the PIN. Paired tokens live in memory only and are dropped at switch-off.

use crate::server::Shared;
use axum::{
    body::Body,
    extract::{ConnectInfo, Request, State},
    http::{header, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::task::JoinHandle;

#[cfg(test)]
mod http_tests;

/// Tests that prime the process-wide `LAN` state (and the stage sessions of `stage_service`) hold this lock for their whole run.
#[cfg(test)]
pub(crate) static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

type ApiErr = (StatusCode, String);

const MAX_SESSIONS: usize = 50;
const LOCK_AFTER: u32 = 5;
const LOCK_FOR: Duration = Duration::from_secs(30);
const NEW_PIN_AFTER_LOCKS: u32 = 3;

/// One paired device. The token never leaves this module (the list shown to the owner carries `id`, `label`, `ip` and `at` only).
struct Session {
    id: String,
    token: String,
    /// "Chrome · Windows" (see `device_label`), empty when the `User-Agent` says nothing we know; never the header itself
    label: String,
    ip: String,
    /// seconds since the Unix epoch
    at: u64,
}

struct Inner {
    on: bool,
    pin: String,
    sessions: VecDeque<Session>,
    ips: Vec<Ipv4Addr>,
    tasks: Vec<JoinHandle<()>>,
    fails: u32,
    locks: u32,
    locked_until: Option<Instant>,
}

static LAN: Mutex<Inner> = Mutex::new(Inner { on: false, pin: String::new(), sessions: VecDeque::new(), ips: Vec::new(), tasks: Vec::new(), fails: 0, locks: 0, locked_until: None });

/// Do the devices of the network see the conversations of this computer? Off by default and always off again when the access is switched
/// off (in memory, like the switch itself). When off, a device of the network gets its own empty history in `history-remote`.
static SHARE_HISTORY: AtomicBool = AtomicBool::new(false);

pub fn share_history() -> bool {
    SHARE_HISTORY.load(Ordering::SeqCst)
}

/// Request header the gate puts on every request that came from the network (any value the client sent is replaced).
const REMOTE_HEADER: &str = "x-buriti-remote";

/// Tests: what `enable` leaves behind, without the real network listeners (a PIN and the addresses the `Host` check accepts).
#[cfg(test)]
pub(crate) fn test_prime(ips: Vec<Ipv4Addr>, pin: &str) {
    let mut l = lan();
    l.on = true;
    l.pin = pin.to_string();
    l.sessions.clear();
    l.ips = ips;
    l.fails = 0;
    l.locks = 0;
    l.locked_until = None;
}

/// Tests: how many devices are paired.
#[cfg(test)]
pub(crate) fn test_sessions() -> usize {
    lan().sessions.len()
}

/// Tests: how the gate classifies a path (`page`, `pair`, `manage` or `api`).
#[cfg(test)]
pub(crate) fn classify_for_test(path: &str, method: &Method) -> &'static str {
    match classify(path, method) {
        Kind::Page => "page",
        Kind::Pair => "pair",
        Kind::Manage => "manage",
        Kind::Api => "api",
    }
}

/// Is the network access on? (The Machines screen shows whether this computer can be a helper.)
pub fn is_on() -> bool {
    lan().on
}

/// The devices that paired TO this computer, without tokens: `id`, `label`, `ip`, `at` (owner screens only).
pub fn paired_devices() -> Vec<Value> {
    lan().devices_json()
}

/// Is this paired device still connected? (The stage service drops the sessions of a device that was revoked; `local` is the owner.)
pub fn device_alive(id: &str) -> bool {
    lan().sessions.iter().any(|s| ct_eq(&s.id, id))
}

/// Did this request come through the network gate? (Recipes read and write files of this computer: owner only.)
pub fn from_network(headers: &axum::http::HeaderMap) -> bool {
    headers.contains_key(REMOTE_HEADER)
}

/// The conversation store for a request: the real one for this computer, a separate empty one for a device of the network unless the
/// owner chose to share the history.
pub fn history_store(st: &Shared, headers: &axum::http::HeaderMap) -> crate::history::HistoryStore {
    if plant_hist(1) {
        return st.history.clone(); // planted: the network sees the owner's history
    }
    if headers.contains_key(REMOTE_HEADER) && !share_history() {
        st.history.sibling(st.paths.home.join("history-remote"))
    } else {
        st.history.clone()
    }
}

/// The PIN now, only while the access is on (the developer log cleans it out of every line).
pub fn current_pin() -> Option<String> {
    let l = lan();
    (l.on && !l.pin.is_empty()).then(|| l.pin.clone())
}

fn lan() -> std::sync::MutexGuard<'static, Inner> {
    LAN.lock().unwrap_or_else(|e| e.into_inner())
}

// ------------------------------------------------------------------------------------------------ pure helpers

/// Private, link-local and carrier-grade-NAT (Tailscale and similar) addresses; never loopback, unspecified or public ones.
pub fn is_private_v4(ip: Ipv4Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() || ip.is_broadcast() || ip.is_multicast() {
        return false;
    }
    let o = ip.octets();
    ip.is_private() || ip.is_link_local() || (o[0] == 100 && (64..=127).contains(&o[1]))
}

/// May the link test (`linktest.rs`) call this address? The same rule as for a peer of the gate: private network addresses only.
pub fn link_target_ok(ip: Ipv4Addr) -> bool {
    peer_allowed(IpAddr::V4(ip))
}

fn peer_ok(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => is_private_v4(v),
        IpAddr::V6(v) => v.to_ipv4_mapped().map(is_private_v4).unwrap_or(false),
    }
}

/// Tests only: lets the real-HTTP tests of the gate connect from 127.0.0.1 (a loopback peer is "not private" for the gate).
#[cfg(test)]
pub(crate) static TEST_LOOPBACK_PEER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The peer rule of the gate. In the program it is exactly `peer_ok`.
fn peer_allowed(ip: IpAddr) -> bool {
    #[cfg(test)]
    if TEST_LOOPBACK_PEER.load(std::sync::atomic::Ordering::SeqCst) && ip.is_loopback() {
        return true;
    }
    peer_ok(ip)
}

/// A short, safe description of the device from its `User-Agent`: "Browser · System" from a fixed list of names, never any part
/// of the header itself (it is text from the network). Empty when nothing is recognised. Only the family is kept, never the version.
pub fn device_label(ua: &str) -> String {
    let u = ua.to_ascii_lowercase();
    // order matters: Edge, Opera and Chrome on iOS carry "chrome" or "safari" too
    let browser = if u.contains("buriti") {
        "Buriti"
    } else if u.contains("edg/") || u.contains("edga/") || u.contains("edgios/") {
        "Edge"
    } else if u.contains("opr/") || u.contains("opera") {
        "Opera"
    } else if u.contains("firefox/") || u.contains("fxios/") {
        "Firefox"
    } else if u.contains("samsungbrowser/") {
        "Samsung Internet"
    } else if u.contains("chrome/") || u.contains("crios/") {
        "Chrome"
    } else if u.contains("safari/") {
        "Safari"
    } else if u.contains("curl/") {
        "curl"
    } else {
        ""
    };
    let os = if u.contains("iphone") {
        "iPhone"
    } else if u.contains("ipad") {
        "iPad"
    } else if u.contains("android") {
        "Android"
    } else if u.contains("windows") {
        "Windows"
    } else if u.contains("mac os x") || u.contains("macintosh") {
        "macOS"
    } else if u.contains("cros") {
        "ChromeOS"
    } else if u.contains("linux") || u.contains("x11") {
        "Linux"
    } else {
        ""
    };
    match (browser, os) {
        ("", "") => String::new(),
        (b, "") => b.to_string(),
        ("", o) => o.to_string(),
        (b, o) => format!("{b} \u{b7} {o}"),
    }
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `Host` must be exactly `<one of our addresses>:<port>`: a name (DNS rebinding) or another address never passes.
pub fn host_allowed(host: &str, ips: &[Ipv4Addr], port: u16) -> bool {
    let Some((h, p)) = host.trim().rsplit_once(':') else { return false };
    if p.parse::<u16>().ok() != Some(port) {
        return false;
    }
    h.parse::<Ipv4Addr>().map(|ip| ips.contains(&ip)).unwrap_or(false)
}

/// The private addresses of this computer, found without sending anything: a UDP socket "connected" to an address picks the
/// interface the system would use, and its local address is ours.
pub fn local_private_ips() -> Vec<Ipv4Addr> {
    let mut v: Vec<Ipv4Addr> = Vec::new();
    for target in ["192.168.0.1:9", "192.168.1.1:9", "10.0.0.1:9", "172.16.0.1:9", "100.64.0.1:9", "8.8.8.8:80"] {
        let Ok(s) = std::net::UdpSocket::bind("0.0.0.0:0") else { continue };
        if s.connect(target).is_err() {
            continue;
        }
        if let Ok(SocketAddr::V4(a)) = s.local_addr() {
            if is_private_v4(*a.ip()) && !v.contains(a.ip()) {
                v.push(*a.ip());
            }
        }
    }
    v
}

fn random_hex(n: usize) -> String {
    let mut raw = vec![0u8; n];
    getrandom::fill(&mut raw).expect("randomness");
    raw.iter().map(|b| format!("{b:02x}")).collect()
}

fn new_pin() -> String {
    // rejection sampling: no modulo bias
    loop {
        let mut b = [0u8; 4];
        getrandom::fill(&mut b).expect("randomness");
        let n = u32::from_le_bytes(b);
        if n < 4_294_000_000 {
            return format!("{:06}", n % 1_000_000);
        }
    }
}

fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[derive(Debug, PartialEq)]
enum Pair {
    Off,
    Locked,
    Wrong,
    Ok(String),
}

impl Inner {
    fn pair(&mut self, pin: &str, now: Instant, label: &str, ip: &str) -> Pair {
        if !self.on {
            return Pair::Off;
        }
        if self.locked_until.map(|t| now < t).unwrap_or(false) {
            return Pair::Locked;
        }
        if !ct_eq(pin.trim(), &self.pin) {
            self.fails += 1;
            if self.fails >= LOCK_AFTER {
                self.fails = 0;
                self.locks += 1;
                self.locked_until = Some(now + LOCK_FOR);
                if self.locks >= NEW_PIN_AFTER_LOCKS {
                    self.locks = 0;
                    self.pin = new_pin(); // somebody is guessing: the old PIN is dead
                }
            }
            return Pair::Wrong;
        }
        self.fails = 0;
        self.locks = 0;
        let t = random_hex(24);
        self.sessions.push_back(Session { id: random_hex(6), token: t.clone(), label: label.to_string(), ip: ip.to_string(), at: now_unix() });
        while self.sessions.len() > MAX_SESSIONS {
            self.sessions.pop_front();
        }
        Pair::Ok(t)
    }

    /// The id of the paired device that owns this token (the gate puts it in a request header for the stage service).
    fn session_id_of(&self, token: &str) -> Option<String> {
        self.sessions.iter().find(|s| ct_eq(&s.token, token)).map(|s| s.id.clone())
    }

    fn session_ok(&self, token: &str) -> bool {
        // compare against every token (no early exit on the first match)
        self.sessions.iter().fold(false, |acc, s| acc | ct_eq(&s.token, token))
    }

    /// Drops one paired device by its id (the token dies with it). `true` when there was such a device. The PIN is renewed, so the device
    /// that was just disconnected cannot walk in again with the old one; the devices that stay connected use their token, not the PIN.
    fn revoke(&mut self, id: &str) -> bool {
        let before = self.sessions.len();
        self.sessions.retain(|s| !ct_eq(&s.id, id));
        let removed = self.sessions.len() != before;
        if removed {
            self.renew_pin();
        }
        removed
    }

    /// Disconnects every device and renews the PIN (the switch stays on).
    fn revoke_all(&mut self) {
        self.sessions.clear();
        self.renew_pin();
    }

    /// A new PIN, never equal to the old one. The wrong-try counters are NOT reset: a new PIN is no way around the lock.
    fn renew_pin(&mut self) {
        if !self.on || plant_hist(4) {
            return;
        }
        loop {
            let p = new_pin();
            if p != self.pin {
                self.pin = p;
                return;
            }
        }
    }

    /// The list for the owner: no token, ever.
    fn devices_json(&self) -> Vec<Value> {
        self.sessions.iter().map(|s| json!({ "id": s.id, "label": s.label, "ip": s.ip, "at": s.at })).collect()
    }
}

#[derive(Debug, PartialEq)]
enum Kind {
    /// the page, its scripts and images
    Page,
    Pair,
    /// `/api/lan/*` (switching on and off): loopback only
    Manage,
    /// `/api/*` and `/v1/*`
    Api,
}

fn classify(path: &str, method: &Method) -> Kind {
    if path == "/api/lan/pair" && method == Method::POST {
        Kind::Pair
    } else if path == "/api/lan" || path.starts_with("/api/lan/") || path == "/api/recipes" || path.starts_with("/api/recipes/") || ((path == "/api/videogen" || path.starts_with("/api/videogen/")) && !crate::videogen::plant(20)) || ((path == "/v1/videos" || path.starts_with("/v1/videos/")) && !crate::videogen::first_frame::plant(6)) || (path == "/api/chats/import" && !plant_a25(2)) || ((path == "/api/sheets" || path.starts_with("/api/sheets/")) && !plant_a25(1) && !(plant_a25(3) && path != "/api/sheets/open")) || path == "/api/compare" || path.starts_with("/api/compare/") || path == "/api/photos" || path.starts_with("/api/photos/") || path.starts_with("/api/machines/") || ((path == "/api/named-models" || path.starts_with("/api/named-models/")) && !crate::named_models::plant(6)) || crate::lora_train_api::is_owner_path(path) || ((path == "/api/autostart" || path == "/api/ui-lang" || path == "/api/instance/open") && !crate::autostart::plant(8)) {
        Kind::Manage
    } else if path == "/api/delete" && !crate::ollama_delete::plant(9) {
        // the Ollama-format model delete is the owner of this computer only (A35-DECIDE; the API key alone does not remove files from the network)
        Kind::Manage
    } else if path == "/api/linktest/run" && !crate::linktest::plant(4) {
        // the link test is started by the owner of this computer only (A22-LINKTEST); its three small measured routes are normal paired API
        Kind::Manage
    } else if !crate::devlog::plant(4) && (path == "/api/devlog" || path == "/api/dev" || path.starts_with("/api/dev/")) {
        // the developer screen (server log, speed of the answers): the owner's computer only (A18-DEVSCREEN)
        Kind::Manage
    } else if path == "/api" || path.starts_with("/api/") || path == "/v1" || path.starts_with("/v1/") {
        Kind::Api
    } else {
        Kind::Page
    }
}

// ------------------------------------------------------------------------------------------------ the gate

fn plain(status: StatusCode, msg: &str) -> Response {
    (status, [(header::CACHE_CONTROL, "no-store")], msg.to_string()).into_response()
}

/// The app that the extra listeners serve: the normal one behind `gate`.
pub fn app(state: Shared) -> Router {
    crate::server::router_with(state.clone(), true).layer(middleware::from_fn_with_state(state, gate))
}

async fn gate(State(st): State<Shared>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request, next: Next) -> Response {
    if !peer_allowed(peer.ip()) {
        return plain(StatusCode::FORBIDDEN, "forbidden");
    }
    let (on, ips) = {
        let l = lan();
        (l.on, l.ips.clone())
    };
    if !on {
        return plain(StatusCode::FORBIDDEN, "network access is off");
    }
    let host_ok = req.headers().get(header::HOST).and_then(|h| h.to_str().ok()).map(|h| host_allowed(h, &ips, st.port)).unwrap_or(false);
    if !host_ok {
        return plain(StatusCode::BAD_REQUEST, "Invalid Host: use the address shown by Buriti, like http://192.168.1.10:8421");
    }
    match classify(req.uri().path(), req.method()) {
        Kind::Manage => plain(StatusCode::FORBIDDEN, "this is only available on the computer that runs Buriti"),
        Kind::Page => next.run(req).await,
        Kind::Pair => pair_request(&st, peer.ip(), req).await,
        Kind::Api => {
            let mut req = req;
            let given = req.headers().get("x-buriti-token").and_then(|h| h.to_str().ok()).unwrap_or("").to_string();
            req.headers_mut().remove(crate::stage_service::DEVICE_HEADER); // never from the client: the gate says who the device is
            if !given.is_empty() && lan().session_ok(&given) {
                if let Some(Ok(v)) = lan().session_id_of(&given).map(|id| HeaderValue::from_str(&id)) {
                    req.headers_mut().insert(crate::stage_service::DEVICE_HEADER, v);
                }
                if let Ok(v) = HeaderValue::from_str(&st.token) {
                    req.headers_mut().insert("x-buriti-token", v);
                }
            } else {
                // not a paired session: the real session token must never come in from the network
                req.headers_mut().remove("x-buriti-token");
            }
            if let Ok(v) = HeaderValue::from_str(&format!("127.0.0.1:{}", st.port)) {
                req.headers_mut().insert(header::HOST, v);
            }
            if !plant_hist(2) {
                req.headers_mut().insert(REMOTE_HEADER, HeaderValue::from_static("1"));
            }
            next.run(req).await
        }
    }
}

async fn pair_request(st: &Shared, peer: IpAddr, req: Request) -> Response {
    let label = device_label(req.headers().get(header::USER_AGENT).and_then(|h| h.to_str().ok()).unwrap_or(""));
    let ip = match peer {
        IpAddr::V6(v) => v.to_ipv4_mapped().map(IpAddr::V4).unwrap_or(peer),
        v => v,
    }
    .to_string();
    let body: Body = req.into_body();
    let Ok(bytes) = axum::body::to_bytes(body, 1024).await else { return plain(StatusCode::BAD_REQUEST, "bad request") };
    let pin = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| v["pin"].as_str().map(str::to_string)).unwrap_or_default();
    let r = lan().pair(&pin, Instant::now(), &label, &ip);
    match r {
        Pair::Off => plain(StatusCode::FORBIDDEN, "network access is off"),
        Pair::Locked => plain(StatusCode::TOO_MANY_REQUESTS, "too many wrong PINs: wait 30 seconds"),
        Pair::Wrong => plain(StatusCode::UNAUTHORIZED, "wrong PIN"),
        Pair::Ok(token) => {
            let key = st.api_key.read().await.clone();
            ([(header::CACHE_CONTROL, "no-store")], Json(json!({ "token": token, "api_key": key, "port": st.port }))).into_response()
        }
    }
}

// ------------------------------------------------------------------------------------------------ switching on and off (loopback only)

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/lan", get(status))
        .route("/lan/enable", post(enable))
        .route("/lan/disable", post(disable))
        .route("/lan/history", post(set_history))
        .route("/lan/revoke", post(revoke))
        .route("/lan/revoke-all", post(revoke_all))
}

fn status_json(port: u16) -> Value {
    let l = lan();
    let urls: Vec<String> = l.ips.iter().map(|ip| format!("http://{ip}:{port}")).collect();
    json!({
        "enabled": l.on,
        "port": port,
        "addresses": l.ips.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
        "urls": urls,
        "pin": if l.on { Some(l.pin.clone()) } else { None },
        "sessions": l.sessions.len(),
        "devices": l.devices_json(),
        "share_history": share_history(),
    })
}

/// `POST /api/lan/revoke {"id": "..."}`: the device's token stops working at its next request (401, the page asks for the PIN again) and the
/// PIN is renewed (the answer carries the new one).
async fn revoke(State(st): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let id = body["id"].as_str().unwrap_or("").to_string();
    let removed = !id.is_empty() && lan().revoke(&id);
    if removed {
        crate::stage_service::drop_device(&id); // the stage sessions it held on this computer end with it
    }
    let mut v = status_json(st.port);
    v["removed"] = json!(removed);
    Json(v)
}

/// `POST /api/lan/revoke-all`: every paired device is disconnected and the PIN is renewed; the switch stays on.
async fn revoke_all(State(st): State<Shared>) -> Json<Value> {
    lan().revoke_all();
    if !crate::stage_service::plant(11) {
        crate::stage_service::drop_all(); // planted bug 11: the stage sessions stay after everybody was disconnected
    }
    Json(status_json(st.port))
}

async fn status(State(st): State<Shared>) -> Json<Value> {
    Json(status_json(st.port))
}

async fn enable(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    if lan().on {
        return Ok(Json(status_json(st.port)));
    }
    let ips = local_private_ips();
    if ips.is_empty() {
        return Err((StatusCode::CONFLICT, crate::errcode::coded("err_lan_no_network", &[], "No private network address was found. Connect this computer to a Wi-Fi or cable network and try again.")));
    }
    let mut listeners = Vec::new();
    let mut last_err = String::new();
    for ip in &ips {
        match tokio::net::TcpListener::bind((*ip, st.port)).await {
            Ok(l) => listeners.push((*ip, l)),
            Err(e) => last_err = format!("{ip}:{}: {e}", st.port),
        }
    }
    if listeners.is_empty() {
        return Err((StatusCode::CONFLICT, crate::errcode::coded_owned("err_lan_bind", vec![last_err.clone()], format!("Could not open the network port: {last_err}"))));
    }
    let bound: Vec<Ipv4Addr> = listeners.iter().map(|(ip, _)| *ip).collect();
    {
        let mut l = lan();
        l.on = true;
        l.pin = new_pin();
        l.sessions.clear();
        l.ips = bound;
        l.fails = 0;
        l.locks = 0;
        l.locked_until = None;
        for (_, listener) in listeners {
            let app = app(st.clone()).into_make_service_with_connect_info::<SocketAddr>();
            l.tasks.push(tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            }));
        }
    }
    eprintln!("[lan] network access ON on {} (port {})", status_json(st.port)["addresses"], st.port);
    Ok(Json(status_json(st.port)))
}

/// Closes the extra listeners and forgets the PIN and every paired session. Also used at shutdown.
pub fn disable_now() {
    let mut l = lan();
    for t in l.tasks.drain(..) {
        t.abort();
    }
    l.on = false;
    l.pin.clear();
    l.sessions.clear();
    l.ips.clear();
    crate::stage_service::drop_all();
    if !plant_hist(3) {
        SHARE_HISTORY.store(false, Ordering::SeqCst);
    }
}

/// Test-only planted defects (BURITI_PLANT_HIST=<n>), to prove that the history checks have teeth. Always false outside tests.
#[cfg(test)]
fn plant_hist(n: u32) -> bool {
    std::env::var("BURITI_PLANT_HIST").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant_hist(_n: u32) -> bool {
    false
}

/// Test-only planted defects of the owner-only route list (BURITI_PLANT_A25_LANROUTES=<n>): 1 = the sheets routes reach the network,
/// 2 = the chat import reaches it, 3 = only `/api/sheets/open` is refused (ask and close leak). Always false outside tests.
#[cfg(test)]
fn plant_a25(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A25_LANROUTES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant_a25(_n: u32) -> bool {
    false
}

/// `POST /api/lan/history {"share": true|false}` (loopback only): show the conversations of this computer to the devices of the network, or not.
async fn set_history(State(st): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    SHARE_HISTORY.store(body["share"].as_bool().unwrap_or(false), Ordering::SeqCst);
    Json(status_json(st.port))
}

async fn disable(State(st): State<Shared>) -> Json<Value> {
    disable_now();
    eprintln!("[lan] network access OFF");
    Json(status_json(st.port))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> Ipv4Addr {
        s.parse().unwrap()
    }

    #[test]
    fn private_ranges() {
        for ok in ["192.168.1.5", "10.0.0.2", "172.16.0.1", "172.31.255.254", "169.254.3.4", "100.64.0.1", "100.127.255.255"] {
            assert!(is_private_v4(ip(ok)), "{ok}");
        }
        for no in ["8.8.8.8", "127.0.0.1", "0.0.0.0", "172.32.0.1", "172.15.0.1", "100.63.0.1", "100.128.0.1", "224.0.0.1", "255.255.255.255", "203.0.113.9"] {
            assert!(!is_private_v4(ip(no)), "{no}");
        }
        assert!(peer_ok("::ffff:192.168.0.7".parse().unwrap()));
        assert!(!peer_ok("::ffff:8.8.8.8".parse().unwrap()));
        assert!(!peer_ok("2001:db8::1".parse().unwrap()));
    }

    #[test]
    fn host_header_must_be_our_address_and_port() {
        let ips = [ip("192.168.1.10")];
        assert!(host_allowed("192.168.1.10:8421", &ips, 8421));
        assert!(host_allowed(" 192.168.1.10:8421 ", &ips, 8421));
        for bad in ["192.168.1.10", "192.168.1.10:8422", "192.168.1.11:8421", "evil.example.com:8421", "localhost:8421", "127.0.0.1:8421", "192.168.1.10.evil.com:8421", "[::1]:8421", ""] {
            assert!(!host_allowed(bad, &ips, 8421), "{bad:?}");
        }
    }

    #[test]
    fn classify_paths() {
        assert_eq!(classify("/", &Method::GET), Kind::Page);
        assert_eq!(classify("/i18n.js", &Method::GET), Kind::Page);
        assert_eq!(classify("/api/lan/pair", &Method::POST), Kind::Pair);
        assert_eq!(classify("/api/lan/pair", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/lan/disable", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/lan", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/lanx", &Method::GET), Kind::Api);
        assert_eq!(classify("/api/dev/state", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/devlog", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/devx", &Method::GET), Kind::Api);
        // named custom models: owner only (loopback), never from the network
        for m in [Method::GET, Method::PUT, Method::DELETE, Method::POST] {
            assert_eq!(classify("/api/named-models", &m), Kind::Manage);
            assert_eq!(classify("/api/named-models/x", &m), Kind::Manage);
        }
        assert_eq!(classify("/api/named-modelsx", &Method::GET), Kind::Api);
        // the Ollama-format model delete: owner only too (A35-DECIDE); the other Ollama routes stay normal paired API
        assert_eq!(classify("/api/delete", &Method::DELETE), Kind::Manage);
        assert_eq!(classify("/api/deletex", &Method::DELETE), Kind::Api);
        assert_eq!(classify("/api/tags", &Method::GET), Kind::Api);
        // start with the system changes this user's login items: owner only (A24-AUTOSTART)
        for m in [Method::GET, Method::POST] {
            assert_eq!(classify("/api/autostart", &m), Kind::Manage);
        }
        assert_eq!(classify("/api/autostartx", &Method::GET), Kind::Api);
        // the tray language record and the "show your page" call of a second start: owner only too (A24-TRAY)
        assert_eq!(classify("/api/ui-lang", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/instance/open", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/ui-langx", &Method::POST), Kind::Api);
        // recipes read and write files of this computer: never from the network (A18-RECIPES)
        assert_eq!(classify("/api/chats/import", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/chats/0123456789abcdef/title", &Method::PUT), Kind::Api);
        // spreadsheets are read from files of this computer and opened by the owner: never from the network (A25-SHEETCHILD)
        for p in ["/api/sheets/open", "/api/sheets/ask", "/api/sheets/close", "/api/sheets/table"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/sheets", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/sheetsx", &Method::GET), Kind::Api);
        assert_eq!(classify("/api/recipes", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/recipes/run", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/recipesx", &Method::GET), Kind::Api);
        // comparing models unloads and loads models of this computer: never from the network (A19-COMPARE)
        assert_eq!(classify("/api/compare/models", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/photos", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/photos/thumb", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/compare/run", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/compare/run/cancel", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/compare/images/models", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/compare/images/run", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/compare/images/picture", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/compare/video/models", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/compare/video/estimate", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/compare/video/run", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/compare/video/job", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/compare/video/cancel", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/compare/video/result", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/comparex", &Method::GET), Kind::Api);
        // the LoRA trainer reads the conversations and takes the whole computer: never from the network (A24-LORAP1); the older adapter routes keep their rule
        for p in ["/api/lora/models", "/api/lora/data/preview", "/api/lora/estimate", "/api/lora/train/start", "/api/lora/train/status", "/api/lora/train/pause", "/api/lora/train/resume", "/api/lora/train/stop", "/api/lora/checkpoints", "/api/lora/checkpoints/delete", "/api/lora/adapters", "/api/lora/adapters/delete", "/api/lora/adapters/export", "/api/lora/adapters/use", "/api/lora/compare"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        // the older adapter routes are owner-only too since 0.8.7 (they change what the model loads)
        for (m, p) in [(Method::GET, "/api/lora"), (Method::POST, "/api/lora/add"), (Method::POST, "/api/lora/remove"), (Method::POST, "/api/lora/scale"), (Method::POST, "/api/lora/validate")] {
            assert_eq!(classify(p, &m), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/lora/modelsx", &Method::GET), Kind::Api);
        // making a video takes hours of the whole computer: never from the network (A23-VIDEOGEN)
        for p in ["/api/videogen/catalog", "/api/videogen/generate", "/api/videogen/job", "/api/videogen/result", "/api/videogen/cancel"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/videogenx", &Method::GET), Kind::Api);
        for p in ["/v1/videos", "/v1/videos/video_0123456789abcdef", "/v1/videos/video_0123456789abcdef/content"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/v1/videosx", &Method::GET), Kind::Api);
        // the link test is started by the owner only; the three small routes it measures are normal paired-token API (A22-LINKTEST)
        assert_eq!(classify("/api/linktest/run", &Method::POST), Kind::Manage);
        for p in ["/api/linktest/ping", "/api/linktest/down", "/api/linktest/up", "/api/linktest/runx"] {
            assert_eq!(classify(p, &Method::GET), Kind::Api, "{p}");
        }
        assert_eq!(classify("/api/settings", &Method::PUT), Kind::Api);
        assert_eq!(classify("/v1/chat/completions", &Method::POST), Kind::Api);
        assert_eq!(classify("/api/chat", &Method::POST), Kind::Api);
    }

    fn on() -> Inner {
        Inner { on: true, pin: "123456".into(), sessions: VecDeque::new(), ips: vec![], tasks: vec![], fails: 0, locks: 0, locked_until: None }
    }

    #[test]
    fn pairing_checks_the_pin_and_locks_after_wrong_tries() {
        let t0 = Instant::now();
        let mut l = on();
        assert_eq!(l.pair("000000", t0, "", ""), Pair::Wrong);
        let Pair::Ok(tok) = l.pair("123456", t0, "", "") else { panic!("right PIN refused") };
        assert_eq!(tok.len(), 48);
        assert!(l.session_ok(&tok));
        assert!(!l.session_ok("nope"));
        assert!(!l.session_ok(""));
        // five wrong tries lock: even the right PIN is refused during the lock, accepted after it
        let mut l = on();
        for _ in 0..LOCK_AFTER {
            assert_eq!(l.pair("111111", t0, "", ""), Pair::Wrong);
        }
        assert_eq!(l.pair("123456", t0, "", ""), Pair::Locked);
        assert_eq!(l.pair("123456", t0 + LOCK_FOR + Duration::from_secs(1), "", "").clone_kind(), "ok");
    }

    impl Pair {
        fn clone_kind(&self) -> &'static str {
            match self {
                Pair::Ok(_) => "ok",
                Pair::Off => "off",
                Pair::Locked => "locked",
                Pair::Wrong => "wrong",
            }
        }
    }

    #[test]
    fn three_locks_change_the_pin() {
        let t0 = Instant::now();
        let mut l = on();
        let mut now = t0;
        for _ in 0..NEW_PIN_AFTER_LOCKS {
            for _ in 0..LOCK_AFTER {
                l.pair("111111", now, "", "");
            }
            now += LOCK_FOR + Duration::from_secs(1);
        }
        assert_ne!(l.pin, "123456", "the PIN must change after repeated guessing");
        assert_eq!(l.pin.len(), 6);
    }

    #[test]
    fn off_refuses_and_sessions_are_capped() {
        let t0 = Instant::now();
        let mut l = on();
        l.on = false;
        assert_eq!(l.pair("123456", t0, "", ""), Pair::Off);
        l.on = true;
        let first = match l.pair("123456", t0, "", "") {
            Pair::Ok(t) => t,
            _ => panic!(),
        };
        for _ in 0..MAX_SESSIONS + 5 {
            l.pair("123456", t0, "", "");
        }
        assert_eq!(l.sessions.len(), MAX_SESSIONS);
        assert!(!l.session_ok(&first), "the oldest session is dropped");
    }

    #[test]
    fn cli_remote_address_parsing() {
        use crate::cli::client::parse_remote;
        assert_eq!(parse_remote("192.168.1.10:8421").unwrap(), ("192.168.1.10".to_string(), 8421));
        assert_eq!(parse_remote("http://10.0.0.5:9000/").unwrap(), ("10.0.0.5".to_string(), 9000));
        assert_eq!(parse_remote("192.168.1.10").unwrap().1, crate::config::DEFAULT_WEB_PORT);
        assert!(parse_remote("my-pc.local:8421").is_err(), "names never work: the server refuses them");
        assert!(parse_remote("192.168.1.10:99999").is_err());
    }

    #[test]
    fn device_labels_keep_only_known_names() {
        let chrome_win = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";
        assert_eq!(device_label(chrome_win), "Chrome \u{b7} Windows");
        let edge = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0";
        assert_eq!(device_label(edge), "Edge \u{b7} Windows");
        let iphone = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1";
        assert_eq!(device_label(iphone), "Safari \u{b7} iPhone");
        let fx = "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0";
        assert_eq!(device_label(fx), "Firefox \u{b7} Linux");
        let android = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Mobile Safari/537.36";
        assert_eq!(device_label(android), "Chrome \u{b7} Android");
        assert_eq!(device_label("buriti-cli/0.6"), "Buriti");
        assert_eq!(device_label(""), "");
        // text from the network never gets through: a hostile header yields nothing, not itself
        let evil = "<script>alert(1)</script> \u{1b}[31m ".repeat(200);
        assert_eq!(device_label(&evil), "");
        let long = format!("{} Firefox/1 {}", "A".repeat(5000), "B".repeat(5000));
        assert_eq!(device_label(&long), "Firefox");
    }

    #[test]
    fn revoke_drops_one_device_and_the_list_has_no_token() {
        let t0 = Instant::now();
        let mut l = on();
        let Pair::Ok(a) = l.pair("123456", t0, "Chrome \u{b7} Windows", "192.168.1.5") else { panic!() };
        let Pair::Ok(b) = l.pair("123456", t0, "Firefox \u{b7} Linux", "192.168.1.6") else { panic!() };
        let list = l.devices_json();
        assert_eq!(list.len(), 2);
        let text = serde_json::to_string(&list).unwrap();
        assert!(!text.contains(&a) && !text.contains(&b), "a token must never be in the list");
        assert_eq!(list[0]["label"], "Chrome \u{b7} Windows");
        assert_eq!(list[1]["ip"], "192.168.1.6");
        let id_a = list[0]["id"].as_str().unwrap().to_string();
        assert_eq!(id_a.len(), 12);
        assert!(!l.revoke("nope") && !l.revoke(""));
        assert_eq!(l.pin, "123456", "nothing was removed: the PIN stays");
        assert!(l.revoke(&id_a));
        assert_ne!(l.pin, "123456", "a disconnected device means a new PIN");
        assert_eq!(l.pin.len(), 6);
        assert!(!l.session_ok(&a), "the revoked token is dead");
        assert!(l.session_ok(&b), "the other device is untouched");
        assert!(!l.revoke(&id_a), "second revoke finds nothing");
    }

    #[test]
    fn pins_are_six_digits() {
        for _ in 0..200 {
            let p = new_pin();
            assert_eq!(p.len(), 6);
            assert!(p.bytes().all(|b| b.is_ascii_digit()));
        }
    }
}
