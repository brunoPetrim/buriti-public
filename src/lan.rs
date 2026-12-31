//! Access from other computers of the same private network (off by default, never remembered across starts).
//!
//! The normal server listens on 127.0.0.1 only and nothing here changes it. When the owner switches the network access on
//! (top bar button of the web page, loopback only), one extra listener is opened **on each private address of this
//! computer** (192.168.x.x, 10.x.x.x, 172.16-31.x.x; 100.64-127.x.x only when the owner ticked that option, never 169.254.x.x),
//! never on 0.0.0.0. Every request that comes through it passes `gate` first:
//! - the peer must be a private address (a forwarded port from the Internet is refused);
//! - the `Host` header must be one of our own private addresses with the port (DNS rebinding: a name never matches);
//! - the page and its scripts are public inside the network, `/api/lan/pair` takes the PIN, `/api/lan/*` is loopback only;
//! - what a paired device may call is an explicit ALLOW-list (`ROUTE_CLASSES`); every other `/api` or `/v1` path is owner-only
//!   (loopback), so a new route is closed to the network until somebody lists it (a test fails until every route has a row);
//! - a listed route needs a **paired session token** (web, CLI) or the API key (`/v1`, Ollama routes), exactly like on loopback.
//!   A paired token is swapped for the real session token and the `Host` is rewritten to loopback, so the existing guards
//!   (`server::guard`, `openai::guard`, `ollama`) decide as they always did.
//!
//! The PIN has 6 digits, is new at every switch-on and dies at switch-off; 5 wrong tries lock pairing for 30 s and 3 such
//! locks change the PIN. Paired tokens live in memory only and are dropped at switch-off.

use crate::server::Shared;
use crate::hardening::{plant_a54, plant_a63};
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
#[cfg(test)]
mod a54_tests;

/// Tests that prime the process-wide `LAN` state (and the stage sessions of `stage_service`) hold this lock for their whole run.
#[cfg(test)]
pub(crate) static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

type ApiErr = (StatusCode, String);

const MAX_SESSIONS: usize = 50;
const LOCK_AFTER: u32 = 5;
const LOCK_FOR: Duration = Duration::from_secs(30);
const NEW_PIN_AFTER_LOCKS: u32 = 3;
/// NET-10 (round a54): the wrong tries of ONE address. After `IP_BACKOFF_AFTER` locks of the same address every further lock lasts twice
/// as long as the one before (up to an hour). At most `MAX_IP_TRIES` addresses are remembered.
const IP_BACKOFF_AFTER: u32 = 3;
const IP_LOCK_MAX: Duration = Duration::from_secs(3600);
const MAX_IP_TRIES: usize = 64;
/// NET-15 (round a54): a paired device that sends nothing for this long is forgotten (the PIN is needed again).
const SESSION_IDLE: Duration = Duration::from_secs(24 * 3600);

/// One paired device. The token never leaves this module (the list shown to the owner carries `id`, `label`, `ip` and `at` only).
struct Session {
    id: String,
    token: String,
    /// "Chrome · Windows" (see `device_label`), empty when the `User-Agent` says nothing we know; never the header itself
    label: String,
    ip: String,
    /// seconds since the Unix epoch
    at: u64,
    /// the last time this device used its token (idle expiry, NET-15)
    seen: Instant,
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
    /// wrong tries of each address (NET-10), at most `MAX_IP_TRIES` addresses
    ip_tries: Vec<IpTry>,
}

/// What one address did at the pairing door: wrong tries since its last lock, how many locks it has had, and until when it is locked.
struct IpTry {
    ip: String,
    fails: u32,
    locks: u32,
    locked_until: Option<Instant>,
}

static LAN: Mutex<Inner> = Mutex::new(Inner { on: false, pin: String::new(), sessions: VecDeque::new(), ips: Vec::new(), tasks: Vec::new(), fails: 0, locks: 0, locked_until: None, ip_tries: Vec::new() });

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
    l.ip_tries.clear();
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

/// Did the owner tick "also accept 100.64.0.0/10 (Tailscale and similar)" when switching the access on? In memory only, off again at
/// switch-off (like the rest of the network state). Link-local 169.254/16 is never accepted.
static ALLOW_CGNAT: AtomicBool = AtomicBool::new(false);

pub fn cgnat_allowed() -> bool {
    ALLOW_CGNAT.load(Ordering::SeqCst)
}

/// 100.64.0.0/10: carrier-grade NAT and Tailscale.
pub fn is_cgnat_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 100 && (64..=127).contains(&o[1])
}

/// The addresses of the private network: RFC 1918 (10/8, 172.16/12, 192.168/16), plus 100.64/10 only when `cgnat` is true. Never
/// loopback, link-local (169.254/16), unspecified, broadcast, multicast or public ones.
pub fn is_private_v4_with(ip: Ipv4Addr, cgnat: bool) -> bool {
    if ip.is_loopback() || ip.is_unspecified() || ip.is_broadcast() || ip.is_multicast() {
        return false;
    }
    if plant_a39(5) {
        return ip.is_private() || ip.is_link_local() || is_cgnat_v4(ip); // planted: the old rule (link-local and CGNAT always)
    }
    ip.is_private() || (cgnat && is_cgnat_v4(ip))
}

/// The rule with the owner's current choice (see `ALLOW_CGNAT`).
pub fn is_private_v4(ip: Ipv4Addr) -> bool {
    is_private_v4_with(ip, cgnat_allowed())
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
    local_private_ips_with(cgnat_allowed())
}

/// Same, with the CGNAT choice given (`enable` decides it before the access is on): without it only RFC 1918 addresses are returned.
pub fn local_private_ips_with(cgnat: bool) -> Vec<Ipv4Addr> {
    let mut v: Vec<Ipv4Addr> = Vec::new();
    for target in ["192.168.0.1:9", "192.168.1.1:9", "10.0.0.1:9", "172.16.0.1:9", "100.64.0.1:9", "8.8.8.8:80"] {
        if !cgnat && target.starts_with("100.") {
            continue;
        }
        let Ok(s) = std::net::UdpSocket::bind("0.0.0.0:0") else { continue };
        if s.connect(target).is_err() {
            continue;
        }
        if let Ok(SocketAddr::V4(a)) = s.local_addr() {
            if is_private_v4_with(*a.ip(), cgnat) && !v.contains(a.ip()) {
                v.push(*a.ip());
            }
        }
    }
    v
}

pub(crate) fn random_hex(n: usize) -> String {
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

pub(crate) fn ct_eq(a: &str, b: &str) -> bool {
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
    /// the PIN was right, but `MAX_SESSIONS` devices are connected
    Full,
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
        if self.ip_locked(ip, now) {
            return Pair::Locked;
        }
        if !ct_eq(pin.trim(), &self.pin) {
            self.note_ip_fail(ip, now);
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
        self.ip_tries.retain(|t| t.ip != ip); // a right PIN clears the record of that address
        // NET-15: nobody who is connected loses the place to a newcomer. Devices silent for a day leave first; then a device that pairs again
        // (its page was closed and the token is gone) takes over its own oldest place, known by its address; anybody else is refused.
        if self.sessions.len() >= MAX_SESSIONS {
            self.forget_silent(now);
        }
        if self.sessions.len() >= MAX_SESSIONS && !plant_a63(6) {
            match self.sessions.iter().position(|s| !ip.is_empty() && s.ip == ip) {
                Some(i) => {
                    self.sessions.remove(i);
                }
                None => return Pair::Full,
            }
        }
        let t = random_hex(24);
        self.sessions.push_back(Session { id: random_hex(6), token: t.clone(), label: label.to_string(), ip: ip.to_string(), at: now_unix(), seen: now });
        while self.sessions.len() > MAX_SESSIONS {
            self.sessions.pop_front();
        }
        Pair::Ok(t)
    }

    /// Is this address locked at the pairing door (NET-10)? An empty address (the unit tests pass none) is never locked here.
    fn ip_locked(&self, ip: &str, now: Instant) -> bool {
        !ip.is_empty() && self.ip_tries.iter().any(|t| t.ip == ip && t.locked_until.map(|u| now < u).unwrap_or(false))
    }

    /// A wrong PIN from `ip`: after `LOCK_AFTER` of them that ADDRESS is locked, for longer each time (`ip_lock_for`). The global counters keep working as before.
    fn note_ip_fail(&mut self, ip: &str, now: Instant) {
        if ip.is_empty() || plant_a54(11) {
            return; // planted: no lock per address
        }
        let i = match self.ip_tries.iter().position(|t| t.ip == ip) {
            Some(i) => i,
            None => {
                if self.ip_tries.len() >= MAX_IP_TRIES {
                    self.ip_tries.remove(0);
                }
                self.ip_tries.push(IpTry { ip: ip.to_string(), fails: 0, locks: 0, locked_until: None });
                self.ip_tries.len() - 1
            }
        };
        let t = &mut self.ip_tries[i];
        t.fails += 1;
        if t.fails >= LOCK_AFTER {
            t.fails = 0;
            t.locks += 1;
            t.locked_until = Some(now + Self::ip_lock_for(t.locks));
        }
    }

    /// How long the `locks`-th lock of one address lasts: `LOCK_FOR` for the first `IP_BACKOFF_AFTER`, then twice as long each time, at most an hour.
    fn ip_lock_for(locks: u32) -> Duration {
        if plant_a54(12) {
            return LOCK_FOR; // planted: no back-off
        }
        let doublings = locks.saturating_sub(IP_BACKOFF_AFTER).min(7);
        (LOCK_FOR * (1u32 << doublings)).min(IP_LOCK_MAX)
    }

    /// The id of the paired device that owns this token (the gate puts it in a request header for the stage service).
    fn session_id_of(&self, token: &str) -> Option<String> {
        self.sessions.iter().find(|s| ct_eq(&s.token, token)).map(|s| s.id.clone())
    }

    fn session_ok(&mut self, token: &str) -> bool {
        self.session_ok_at(token, Instant::now())
    }

    /// Forgets the devices that sent nothing for `SESSION_IDLE` (NET-15).
    fn forget_silent(&mut self, now: Instant) {
        if !plant_a54(13) {
            self.sessions.retain(|s| now.saturating_duration_since(s.seen) < SESSION_IDLE);
        }
    }

    /// Is this token a live paired session at `now`? A device that sent nothing for `SESSION_IDLE` is forgotten first (NET-15) and a valid
    /// use renews it. The compare runs against every token (no early exit on the first match).
    fn session_ok_at(&mut self, token: &str, now: Instant) -> bool {
        self.forget_silent(now);
        let mut ok = false;
        for s in self.sessions.iter_mut() {
            if ct_eq(&s.token, token) {
                if !plant_a54(14) {
                    s.seen = now;
                }
                ok = true;
            }
        }
        ok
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

/// What a paired device of the network may do with a route (the rest of the owner's routes are `Manage`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RouteClass {
    /// any method, for a paired device (token) or the API key (`/v1`, Ollama)
    Api,
    /// GET and HEAD only; any other method is the owner's
    ApiRead,
    /// the owner of this computer only (loopback)
    Manage,
}

const API: RouteClass = RouteClass::Api;
const READ: RouteClass = RouteClass::ApiRead;
const OWNER: RouteClass = RouteClass::Manage;

/// THE LIST of the routes: every `.route("...")` of the program has a row here (a test scans the sources and fails for a route without
/// one). A row covers its path and everything below it (`/api/chats` covers `/api/chats/<id>/title`); the LONGEST row wins
/// (`/api/chats/import` is the owner's although `/api/chats` is open). A path without a row is `Manage`, so a new route is closed to the
/// network until it is listed here on purpose. To open one to paired devices, add it as `API` (or `READ`) and say why.
/// Rule for a row: a route that takes a file system path, starts a job or a process, changes settings, or shows where things are on disk is `OWNER`.
pub(crate) const ROUTE_CLASSES: &[(&str, RouteClass)] = &[
    // ---- chat and its history (a device of the network has its own history unless the owner shares it, see `history_store`)
    ("/api/chat", API),
    ("/api/chats", API),
    ("/api/chats/import", OWNER),
    ("/api/conv-state", API),
    ("/api/organize", API),
    ("/api/translate", API),
    ("/api/translate/opus", OWNER), // downloads and deletes a model (a71)
    ("/api/transcribe", API),
    ("/api/attach", API),
    // ---- what the page reads on start (read only)
    ("/api/settings", READ),
    ("/api/models", READ),
    ("/api/models/delete", OWNER),
    ("/api/engine/status", READ),
    ("/api/catalog", READ),
    ("/api/catalog/download", OWNER),
    ("/api/vision", READ),
    ("/api/audio", READ),
    ("/api/thinking", READ),
    ("/api/answer-now", API), // the random name of the request is the permission (A64)
    ("/api/fit", READ),
    ("/api/fit/speed", OWNER), // reads a file of the disk (A44)
    ("/api/resources", READ),
    ("/api/parallel", READ),
    ("/api/loaded", READ),
    ("/api/downloads", READ),
    ("/api/downloads/cancel", OWNER),
    ("/api/system", READ),
    ("/api/disk", READ),
    ("/api/whisper", READ),
    ("/api/whisper/download", OWNER),
    // ---- a model split between computers (the helper side) and the link test measured routes
    ("/api/stage", API),
    ("/api/linktest/ping", API),
    ("/api/linktest/down", API),
    ("/api/linktest/up", API),
    ("/api/linktest/report", API),
    ("/api/cli", API),
    // ---- the Ollama-format routes that read or chat (the rest of them are the owner's)
    ("/api/generate", API),
    ("/api/embed", API),
    ("/api/embeddings", API),
    ("/api/tags", API),
    ("/api/show", API),
    ("/api/ps", API),
    ("/api/version", API),
    // ---- the OpenAI and Anthropic shaped routes (their own key guard)
    ("/v1/audio/transcriptions", API),
    ("/v1/audio/translations", API),
    ("/v1/audio/speech", OWNER), // a speech job runs the engine on this computer and the text is private: the owner of this computer only
    ("/v1/chat/completions", API),
    ("/v1/completions", API),
    ("/v1/embeddings", API),
    ("/v1/files", OWNER), // files kept on this computer for its owner (a70)
    ("/v1/fim/plan", API),
    ("/v1/images/generations", API),
    ("/v1/messages", API),
    ("/v1/models", API),
    ("/v1/rerank", API),
    ("/v1/responses", API),
    ("/v1/videos", OWNER),
    ("/v1/systemone", OWNER), // a decision model is loaded on this computer for its owner; a paired device does not get one
    // ---- the owner of this computer only
    ("/metrics", OWNER), // the only API route outside `/api` and `/v1`: the use of this computer, for a monitoring program on it (a70)
    ("/api/lan", OWNER),
    ("/api/linktest", OWNER),
    ("/api/advisor", OWNER),
    ("/api/offline-kit", OWNER),
    ("/api/engine", OWNER),
    ("/api/gpu", OWNER),
    ("/api/quantize", OWNER),
    ("/api/convert", OWNER),
    ("/api/apikey", OWNER),
    ("/api/update", OWNER),
    ("/api/fs", OWNER),
    ("/api/search", OWNER),
    ("/api/photos", OWNER),
    ("/api/imatrix", OWNER),
    ("/api/lora", OWNER),
    ("/api/connect", OWNER),
    ("/api/named-models", OWNER),
    ("/api/hf", OWNER),
    ("/api/mlx", OWNER),
    ("/api/st", OWNER),
    ("/api/network", OWNER),
    ("/api/devlog", OWNER),
    ("/api/dev", OWNER),
    ("/api/report", OWNER),
    ("/api/helpme", OWNER),
    ("/api/imagegen", OWNER),
    ("/api/videogen", OWNER),
    ("/api/imgtools", OWNER), // reads a picture of this computer and writes the result into a folder the owner chose (a56)
    ("/api/audiogen", OWNER),
    ("/api/diar", OWNER), // the files of the speaker models (a70)
    ("/api/forecast", OWNER), // reads the open spreadsheets, like /api/sheets (a71)
    ("/api/recipes", OWNER),
    ("/api/agent", OWNER), // reads and writes files of this computer and calls tools (a64): the owner of this computer only
    ("/api/compare", OWNER),
    ("/api/jobs/batch", OWNER), // many prompts through the loaded model into a file of the chosen folder (a56): the owner of this computer only
    ("/api/lowprec", OWNER), // reads a sample of the weights of the chosen model file, for seconds (a72): the owner of this computer only
    ("/api/memory", OWNER), // the cache of the loaded model and the expert counter (a POST switches the counter): the owner of this computer only
    ("/api/remember", OWNER), // what the owner saved about themselves (a64): never read or used from the network
    ("/api/sheets", OWNER),
    ("/api/interp", OWNER), // runs a program on this computer over the table of an opened sheet (a55)
    ("/api/mcp", OWNER), // starts programs of other people and holds their tokens (a64): the owner of this computer only
    ("/api/grpo", OWNER), // trains a small model from rule-based rewards on this computer (a56)
    ("/api/tinytrain", OWNER), // trains a tiny model from zero on a text file of this computer and shows where the result is (a72)
    ("/api/machines", OWNER),
    ("/api/autostart", OWNER),
    ("/api/files-store", OWNER), // the list of the files kept for `/v1/files`, with their names (a70)
    ("/api/ui-lang", OWNER),
    ("/api/instance", OWNER),
    ("/api/instance/enter", OWNER), // the one-time code of the browser of this computer (a63): never from the network, which has the PIN
    ("/api/instance/code", OWNER),
    ("/api/runlog", OWNER),
    ("/api/health", OWNER), // the readings of this computer and the switches of the recorder (a72)
    ("/api/delete", OWNER),
    ("/api/pull", OWNER),
    ("/api/push", OWNER),
    ("/api/create", OWNER),
    ("/api/copy", OWNER),
    ("/api/blobs", OWNER),
];

/// The row of a path: the longest row that covers it (same path, or the path continues with `/`).
pub(crate) fn route_row(path: &str) -> Option<RouteClass> {
    let mut best: Option<(usize, RouteClass)> = None;
    for (prefix, class) in ROUTE_CLASSES.iter() {
        if plant_a39(8) && *prefix == "/api/runlog" {
            continue; // planted: a row that went missing (only the route scan notices; the default is the same class)
        }
        let n = prefix.len();
        let hit = path == *prefix || (path.len() > n && path.starts_with(*prefix) && path.as_bytes()[n] == b'/');
        if hit && best.map(|(l, _)| n > l).unwrap_or(true) {
            best = Some((n, *class));
        }
    }
    best.map(|(_, c)| c)
}

/// Planted defects of the older owner-only rules (each one re-opens one route family to the network; see the `plant*` helpers).
fn planted_open(path: &str) -> bool {
    let under = |p: &str| path == p || (path.len() > p.len() && path.starts_with(p) && path.as_bytes()[p.len()] == b'/');
    (under("/api/videogen") && crate::videogen::plant(20))
        || ((under("/api/audiogen") || path == "/v1/audio/speech") && crate::audiogen_api::lan_open())
        || (under("/v1/videos") && crate::videogen::first_frame::plant(6))
        || (path == "/metrics" && crate::metrics::plant(2))
        || (under("/v1/files") && crate::metrics::plant(17))
        || (under("/api/files-store") && crate::metrics::plant(25))
        || (path == "/api/chats/import" && plant_a25(2))
        || (under("/api/sheets") && (plant_a25(1) || (plant_a25(3) && path != "/api/sheets/open")))
        || (under("/api/named-models") && crate::named_models::plant(6))
        || ((path == "/api/autostart" || path == "/api/ui-lang" || path == "/api/instance/open") && crate::autostart::plant(8))
        || (path == "/api/delete" && crate::ollama_delete::plant(9))
        || (path == "/api/linktest/run" && crate::linktest::plant(4))
        || ((path == "/api/devlog" || under("/api/dev")) && crate::devlog::plant(4))
        || (under("/api/lora") && !crate::lora_train_api::is_owner_path("/api/lora/models"))
        || (plant_a39(2) && (path == "/api/fs" || under("/api/search")))
        || (under("/api/jobs/batch") && crate::native::model::layer_stream::plant() == 15)
}

fn classify(path: &str, method: &Method) -> Kind {
    if path == "/api/lan/pair" && method == Method::POST {
        return Kind::Pair;
    }
    if !(path == "/api" || path.starts_with("/api/") || path == "/v1" || path.starts_with("/v1/") || path.trim_end_matches('/') == "/metrics") {
        return Kind::Page; // the page, its scripts and images
    }
    if planted_open(path) {
        return Kind::Api;
    }
    let read = method == Method::GET || method == Method::HEAD;
    match route_row(path) {
        Some(RouteClass::Api) => Kind::Api,
        Some(RouteClass::ApiRead) if read || plant_a39(7) => Kind::Api,
        _ if plant_a39(1) => Kind::Api, // planted: the old deny-list, everything not listed as the owner's is open
        _ => Kind::Manage,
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
        Pair::Full => plain(StatusCode::SERVICE_UNAVAILABLE, "too many devices are connected: disconnect one in the network window"),
        Pair::Ok(token) => {
            // The answer carries the paired token and the port only. The `/v1` API key is NOT handed out: no page or CLI of the
            // network uses it (the web page and the CLI work with the token; editors get the key from the owner), and one shared key
            // that every paired device keeps is what NET-04 was about.
            let mut answer = json!({ "token": token, "port": st.port });
            if plant_a39(4) {
                answer["api_key"] = json!(st.api_key.read().await.clone()); // planted: the key goes to every paired device
            }
            ([(header::CACHE_CONTROL, "no-store")], Json(answer)).into_response()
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
        "allow_cgnat": cgnat_allowed(),
    })
}

/// `POST /api/lan/revoke {"id": "..."}`: the device's token stops working at its next request (401, the page asks for the PIN again) and the
/// PIN is renewed (the answer carries the new one).
async fn revoke(State(st): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    let id = body["id"].as_str().unwrap_or("").to_string();
    let removed = !id.is_empty() && lan().revoke(&id);
    if removed {
        crate::stage_service::drop_device(&id); // the stage sessions it held on this computer end with it
        rotate_api_key(&st).await; // the `/v1` and Ollama key a disconnected device may know stops working
    }
    let mut v = status_json(st.port);
    v["removed"] = json!(removed);
    Json(v)
}

/// A new persistent API key, written atomically (`Paths::new_api_key`, the same as "regenerate" in the API screen) and put in the state
/// that `openai::guard` and the Ollama guard compare against, so the old key is dead at the next request. A failure to write the file
/// leaves the old key in force (and is logged): the disconnection itself is never undone.
async fn rotate_api_key(st: &Shared) {
    if plant_a39(3) {
        return; // planted: revoking leaves the API key alone
    }
    match st.paths.new_api_key() {
        Ok(key) => {
            *st.api_key.write().await = key.clone();
            crate::devlog::add_secret(&key);
            eprintln!("[lan] API key renewed after a device was disconnected (editors need the new key from the API screen)");
        }
        Err(e) => eprintln!("[lan] could not renew the API key: {e}"),
    }
}

/// `POST /api/lan/revoke-all`: every paired device is disconnected and the PIN is renewed; the switch stays on.
async fn revoke_all(State(st): State<Shared>) -> Json<Value> {
    lan().revoke_all();
    if !crate::stage_service::plant(11) {
        crate::stage_service::drop_all(); // planted bug 11: the stage sessions stay after everybody was disconnected
    }
    rotate_api_key(&st).await;
    Json(status_json(st.port))
}

async fn status(State(st): State<Shared>) -> Json<Value> {
    Json(status_json(st.port))
}

/// `POST /api/lan/enable` with an optional JSON body `{"allow_cgnat": true}`: also accept the 100.64.0.0/10 addresses (Tailscale and similar;
/// default off, remembered only until the access is switched off). Any other or missing body means "RFC 1918 addresses only".
async fn enable(State(st): State<Shared>, body: axum::body::Bytes) -> Result<Json<Value>, ApiErr> {
    if lan().on {
        return Ok(Json(status_json(st.port)));
    }
    let want_cgnat = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v["allow_cgnat"].as_bool()).unwrap_or(false);
    let ips = local_private_ips_with(want_cgnat);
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
    ALLOW_CGNAT.store(want_cgnat, Ordering::SeqCst); // before the first request can arrive: the peer test reads it
    {
        let mut l = lan();
        l.on = true;
        l.pin = new_pin();
        l.sessions.clear();
        l.ips = bound;
        l.fails = 0;
        l.locks = 0;
        l.locked_until = None;
        l.ip_tries.clear();
        for (_, listener) in listeners {
            let app = app(st.clone()).into_make_service_with_connect_info::<SocketAddr>();
            // connection cap and timeouts (NET-09); `tap_io` keeps `ConnectInfo<SocketAddr>` working for the wrapped listener
            let listener = {
                use axum::serve::ListenerExt;
                crate::netguard::GuardedListener::new(listener, crate::netguard::LAN_LIMITS).tap_io(|_io: &mut crate::netguard::GuardedIo| {})
            };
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
    ALLOW_CGNAT.store(false, Ordering::SeqCst);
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

/// Test-only planted defects of the network gate and its key (BURITI_PLANT_A39_LAN=<n>; the search folder rule has its own copy in
/// `search/mod.rs`): 1 = a route without a row is open to the network (the old deny-list), 2 = `/api/fs` and `/api/search/*` are open,
/// 3 = revoking a device keeps the API key, 4 = the pairing answer carries the API key, 5 = link-local and CGNAT addresses count as
/// private without the owner's choice, 6 = (search) only single files of the key folder are excluded, 7 = a read-only route accepts any
/// method, 8 = the `/api/runlog` row is missing (only the route scan notices). Always false outside tests.
#[cfg(test)]
fn plant_a39(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A39_LAN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant_a39(_n: u32) -> bool {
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
        // by default only RFC 1918 (NET-08); the global choice is never touched here (tests run in parallel), the pure rule takes it as an argument
        for ok in ["192.168.1.5", "10.0.0.2", "172.16.0.1", "172.31.255.254"] {
            assert!(is_private_v4_with(ip(ok), false), "{ok}");
            assert!(is_private_v4_with(ip(ok), true), "{ok}");
        }
        for no in ["8.8.8.8", "127.0.0.1", "0.0.0.0", "172.32.0.1", "172.15.0.1", "100.63.0.1", "100.128.0.1", "224.0.0.1", "255.255.255.255", "203.0.113.9"] {
            assert!(!is_private_v4_with(ip(no), false), "{no}");
            assert!(!is_private_v4_with(ip(no), true), "{no}");
        }
        // carrier-grade NAT (Tailscale): only when the owner chose it
        for cg in ["100.64.0.1", "100.100.1.1", "100.127.255.255"] {
            assert!(!is_private_v4_with(ip(cg), false), "{cg} must be refused by default");
            assert!(is_private_v4_with(ip(cg), true), "{cg} must be accepted with the option");
        }
        // link-local never, with or without the option
        for ll in ["169.254.3.4", "169.254.0.1"] {
            assert!(!is_private_v4_with(ip(ll), false) && !is_private_v4_with(ip(ll), true), "{ll}");
        }
        assert!(!cgnat_allowed(), "the option is off unless the owner switched the access on with it");
        assert!(peer_ok("::ffff:192.168.0.7".parse().unwrap()));
        assert!(!peer_ok("::ffff:8.8.8.8".parse().unwrap()));
        assert!(!peer_ok("::ffff:100.64.0.9".parse().unwrap()), "a CGNAT peer is refused by default");
        assert!(!peer_ok("2001:db8::1".parse().unwrap()));
        // whatever addresses this computer has, the default selection holds nothing outside RFC 1918
        for a in local_private_ips_with(false) {
            assert!(a.is_private(), "{a}");
        }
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
        assert_eq!(classify("/lang/en.js", &Method::GET), Kind::Page);
        assert_eq!(classify("/api/lan/pair", &Method::POST), Kind::Pair);
        assert_eq!(classify("/api/lan/pair", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/lan/disable", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/lan", &Method::GET), Kind::Manage);
        // since the allow-list (NET-05) a path with no row is the owner's, not open: the "x" paths below are unknown routes
        assert_eq!(classify("/api/lanx", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/dev/state", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/devlog", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/devx", &Method::GET), Kind::Manage);
        // named custom models: owner only (loopback), never from the network
        for m in [Method::GET, Method::PUT, Method::DELETE, Method::POST] {
            assert_eq!(classify("/api/named-models", &m), Kind::Manage);
            assert_eq!(classify("/api/named-models/x", &m), Kind::Manage);
        }
        assert_eq!(classify("/api/named-modelsx", &Method::GET), Kind::Manage);
        // the Ollama-format model delete: owner only too (A35-DECIDE); the other Ollama routes stay normal paired API
        assert_eq!(classify("/api/delete", &Method::DELETE), Kind::Manage);
        assert_eq!(classify("/api/deletex", &Method::DELETE), Kind::Manage);
        assert_eq!(classify("/api/tags", &Method::GET), Kind::Api);
        // start with the system changes this user's login items: owner only (A24-AUTOSTART)
        for m in [Method::GET, Method::POST] {
            assert_eq!(classify("/api/autostart", &m), Kind::Manage);
        }
        assert_eq!(classify("/api/autostartx", &Method::GET), Kind::Manage);
        // the tray language record and the "show your page" call of a second start: owner only too (A24-TRAY)
        assert_eq!(classify("/api/ui-lang", &Method::POST), Kind::Manage);
        for p in ["/api/instance/open", "/api/instance/enter", "/api/instance/code"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/ui-langx", &Method::POST), Kind::Manage);
        // recipes read and write files of this computer: never from the network (A18-RECIPES)
        assert_eq!(classify("/api/chats/import", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/chats/0123456789abcdef/title", &Method::PUT), Kind::Api);
        // spreadsheets are read from files of this computer and opened by the owner: never from the network (A25-SHEETCHILD)
        for p in ["/api/sheets/open", "/api/sheets/ask", "/api/sheets/close", "/api/sheets/table"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/sheets", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/sheetsx", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/recipes", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/recipes/run", &Method::POST), Kind::Manage);
        assert_eq!(classify("/api/recipesx", &Method::GET), Kind::Manage);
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
        assert_eq!(classify("/api/comparex", &Method::GET), Kind::Manage);
        // the LoRA trainer reads the conversations and takes the whole computer: never from the network (A24-LORAP1); the older adapter routes keep their rule
        for p in ["/api/lora/models", "/api/lora/data/preview", "/api/lora/estimate", "/api/lora/train/start", "/api/lora/train/status", "/api/lora/train/pause", "/api/lora/train/resume", "/api/lora/train/stop", "/api/lora/checkpoints", "/api/lora/checkpoints/delete", "/api/lora/adapters", "/api/lora/adapters/delete", "/api/lora/adapters/export", "/api/lora/adapters/use", "/api/lora/compare", "/api/lora/join", "/api/lora/join/plan", "/api/lora/join/status", "/api/lora/join/cancel"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        // the older adapter routes are owner-only too since 0.8.7 (they change what the model loads)
        for (m, p) in [(Method::GET, "/api/lora"), (Method::POST, "/api/lora/add"), (Method::POST, "/api/lora/remove"), (Method::POST, "/api/lora/scale"), (Method::POST, "/api/lora/validate")] {
            assert_eq!(classify(p, &m), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/lora/modelsx", &Method::GET), Kind::Manage);
        // making a video takes hours of the whole computer: never from the network (A23-VIDEOGEN)
        for p in ["/api/videogen/catalog", "/api/videogen/generate", "/api/videogen/job", "/api/videogen/result", "/api/videogen/cancel"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/api/videogenx", &Method::GET), Kind::Manage);
        for p in ["/v1/videos", "/v1/videos/video_0123456789abcdef", "/v1/videos/video_0123456789abcdef/content"] {
            assert_eq!(classify(p, &Method::POST), Kind::Manage, "{p}");
        }
        assert_eq!(classify("/v1/videosx", &Method::GET), Kind::Manage);
        // the link test is started by the owner only; the three small routes it measures are normal paired-token API (A22-LINKTEST)
        assert_eq!(classify("/api/linktest/run", &Method::POST), Kind::Manage);
        for p in ["/api/linktest/ping", "/api/linktest/down", "/api/linktest/up"] {
            assert_eq!(classify(p, &Method::GET), Kind::Api, "{p}");
        }
        assert_eq!(classify("/api/linktest/runx", &Method::GET), Kind::Manage);
        assert_eq!(classify("/api/linktest/reports", &Method::GET), Kind::Manage, "the list of the measurements is the owner's");
        assert_eq!(classify("/api/linktest/report", &Method::POST), Kind::Api, "a device sends its own measurement");
        assert_eq!(classify("/api/settings", &Method::GET), Kind::Api);
        assert_eq!(classify("/api/settings", &Method::PUT), Kind::Manage, "a device reads the settings, it does not change them (NET-05)");
        assert_eq!(classify("/v1/chat/completions", &Method::POST), Kind::Api);
        assert_eq!(classify("/api/chat", &Method::POST), Kind::Api);
    }

    /// NET-05 / NET-01: the gate is an allow-list. A route nobody classified is the owner's, and the routes that read or write the disk
    /// are the owner's by name.
    #[test]
    fn unknown_routes_are_owner_only() {
        for p in ["/api/zzz-new-route", "/api/zzz/deeper/still", "/v1/zzz-new-route", "/api", "/v1", "/api/engine/start", "/api/models/delete", "/api/apikey", "/api/network", "/api/hf/download", "/api/mlx/download", "/api/helpme/start", "/api/imagegen/generate", "/api/report/prepare"] {
            for m in [Method::GET, Method::POST, Method::PUT, Method::DELETE] {
                assert_eq!(classify(p, &m), Kind::Manage, "{m} {p}");
            }
        }
    }

    #[test]
    fn the_disk_reading_routes_are_owner_only() {
        for p in ["/api/fs", "/api/search", "/api/search/read", "/api/search/inspect", "/api/search/index", "/api/search/0123456789abcdef/query", "/api/search/0123456789abcdef/update"] {
            for m in [Method::GET, Method::POST, Method::DELETE] {
                assert_eq!(classify(p, &m), Kind::Manage, "{m} {p}");
            }
        }
    }

    #[test]
    fn what_a_phone_needs_stays_open() {
        for (m, p) in [
            (Method::POST, "/api/chat"),
            (Method::GET, "/api/chats"),
            (Method::POST, "/api/chats"),
            (Method::PUT, "/api/chats/0123456789abcdef"),
            (Method::DELETE, "/api/chats/0123456789abcdef"),
            (Method::PUT, "/api/chats/0123456789abcdef/title"),
            (Method::GET, "/api/models"),
            (Method::GET, "/api/engine/status"),
            (Method::GET, "/api/settings"),
            (Method::GET, "/api/catalog"),
            (Method::POST, "/api/translate"),
            (Method::GET, "/api/translate/models"),
            (Method::POST, "/api/transcribe"),
            (Method::POST, "/api/attach/pdf"),
            (Method::POST, "/api/attach/pdf-page"),
            (Method::POST, "/api/attach/docx"),
            (Method::POST, "/api/stage/open"),
            (Method::POST, "/api/stage/forward"),
            (Method::GET, "/api/stage/info"),
            (Method::POST, "/api/stage/close"),
            (Method::GET, "/api/organize"),
            (Method::POST, "/api/generate"),
            (Method::GET, "/api/tags"),
            (Method::GET, "/v1/models"),
            (Method::POST, "/v1/messages"),
            (Method::POST, "/v1/embeddings"),
        ] {
            assert_eq!(classify(p, &m), Kind::Api, "{m} {p}");
        }
        // the read-only rows refuse a write
        for p in ["/api/models", "/api/engine/status", "/api/catalog", "/api/downloads"] {
            for m in [Method::POST, Method::PUT, Method::DELETE] {
                assert_eq!(classify(p, &m), Kind::Manage, "{m} {p}");
            }
        }
    }

    /// Every `.route("...")` literal of the program (files outside the tests) as `(file, literal)`; a `.route(` whose first argument is not a
    /// string literal (other than `self.route(`, a method of the stream parsers) is reported with the literal `<not a literal>`.
    fn route_literals(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                route_literals(&p, out);
                continue;
            }
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if !name.ends_with(".rs") || name.contains("test") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            let text = text.replace("\r\n", "\n");
            let end = text.find("\nmod tests {").unwrap_or(text.len());
            // comment lines are not code: a doc comment that shows `.route("...")` must not count as a route
            let code_owned: String = text[..end].lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
            let code = code_owned.as_str();
            let mut from = 0usize;
            while let Some(i) = code[from..].find(".route(") {
                let at = from + i;
                from = at + ".route(".len();
                if code[..at].ends_with("self") {
                    continue;
                }
                let rest = code[from..].trim_start();
                match rest.strip_prefix('"').and_then(|q| q.find('"').map(|j| q[..j].to_string())) {
                    Some(lit) => out.push((name.clone(), lit)),
                    None => out.push((name.clone(), "<not a literal>".to_string())),
                }
            }
        }
    }

    /// Speaking is the owner's (A40-TTSAPI): the engine of this computer and a private text. Every audiogen route and `/v1/audio/speech` are owner-only,
    /// for every method, and the neighbours keep their class. (`BURITI_PLANT_A40_TTSAPI=7` opens them: this test must fail.)
    #[test]
    fn a40_ttsapi_the_audio_routes_are_owner_only() {
        for p in ["/api/audiogen/models", "/api/audiogen/speak", "/api/audiogen/jobs", "/api/audiogen/file/0123456789abcdef", "/api/audiogen/download", "/api/audiogen/settings", "/api/audiogen/item/delete", "/v1/audio/speech"] {
            for m in [Method::GET, Method::POST] {
                assert_eq!(classify(p, &m), Kind::Manage, "{p}");
            }
        }
        assert_eq!(route_row("/api/audiogen/speak"), Some(RouteClass::Manage));
        assert_eq!(route_row("/v1/audio/speech"), Some(RouteClass::Manage));
        assert_eq!(classify("/api/audiogenx", &Method::GET), Kind::Manage);
        assert_eq!(classify("/v1/audio/transcriptions", &Method::POST), Kind::Api, "the other audio routes keep their class");
    }

    /// The batch job takes a file path, writes a file and keeps the model of this computer busy for hours (A56-STREAM): every route of it is
    /// owner-only, for every method, and the neighbours keep their class. (`BURITI_PLANT_A56_STREAM=15` opens them: this test must fail.)
    #[test]
    fn a56_stream_the_batch_job_routes_are_owner_only() {
        for p in ["/api/jobs/batch", "/api/jobs/batch/preview", "/api/jobs/batch/models", "/api/jobs/batch/stream", "/api/jobs/batch/7", "/api/jobs/batch/7/pause", "/api/jobs/batch/7/resume", "/api/jobs/batch/7/cancel"] {
            for m in [Method::GET, Method::POST] {
                assert_eq!(classify(p, &m), Kind::Manage, "{m} {p}");
            }
        }
        assert_eq!(route_row("/api/jobs/batch"), Some(RouteClass::Manage));
        assert_eq!(route_row("/api/jobs/batch/7/cancel"), Some(RouteClass::Manage));
        assert_eq!(route_row("/api/jobs/batchx"), None, "a prefix must end at a path boundary");
        assert_eq!(classify("/api/chats", &Method::GET), Kind::Api, "the neighbours keep their class");
    }

    /// The numbers of the use of this computer and the files kept for `/v1` are the owner's (a70). (`BURITI_PLANT_A70_API=2`, `17` and `25` open them.)
    #[test]
    fn a70_api_metrics_and_files_are_owner_only() {
        for p in ["/metrics", "/metrics/", "/v1/files", "/v1/files/file-0123456789abcdef01234567", "/v1/files/file-0123456789abcdef01234567/content", "/api/files-store", "/api/files-store/file-0123456789abcdef01234567"] {
            for m in [Method::GET, Method::POST, Method::DELETE] {
                assert_eq!(classify(p, &m), Kind::Manage, "{m} {p}");
            }
        }
        assert_eq!(classify("/v1/filesx", &Method::GET), Kind::Manage);
        assert_eq!(classify("/metrics.js", &Method::GET), Kind::Page, "the page keeps its files");
    }

    /// NET-05: a developer who adds a route must classify it. The sources are scanned for `.route("...")` and every path has to be covered
    /// by a row of `ROUTE_CLASSES` (open or owner-only, but written down). The router nests the API routes under `/api` and the OpenAI
    /// ones under `/v1`; the Ollama ones are written in full, so each literal is tried in all three spellings.
    #[test]
    fn every_route_is_classified() {
        let mut lits = Vec::new();
        route_literals(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut lits);
        assert!(lits.len() > 150, "the scan found only {} routes: the source folder moved?", lits.len());
        let mut missing = Vec::new();
        for (file, lit) in &lits {
            // the page, its scripts and images are not API routes (`classify` serves them to the network on purpose)
            if lit == "/" || lit.ends_with(".js") || lit.ends_with(".ico") || lit.starts_with("/images/") || lit == "/lang/{file}" {
                continue;
            }
            let spellings = [format!("/api{lit}"), format!("/v1{lit}"), lit.clone()];
            if !spellings.iter().any(|s| route_row(s).is_some()) {
                missing.push(format!("{file}: {lit}"));
            }
        }
        assert!(missing.is_empty(), "routes with no row in lan::ROUTE_CLASSES (add one, as API/READ for a phone or OWNER for this computer only):\n  {}", missing.join("\n  "));
    }

    #[test]
    fn the_route_table_is_well_formed() {
        for (i, (p, _)) in ROUTE_CLASSES.iter().enumerate() {
            assert!(p.starts_with("/api/") || p.starts_with("/v1/") || *p == "/metrics", "{p}");
            assert!(!p.ends_with('/') && !p.contains("//") && !p.contains('{'), "{p}");
            for (q, _) in &ROUTE_CLASSES[i + 1..] {
                assert_ne!(p, q, "a row twice: {p}");
            }
        }
        // the longest row wins
        assert_eq!(route_row("/api/chats/import"), Some(RouteClass::Manage));
        assert_eq!(route_row("/api/chats/abc"), Some(RouteClass::Api));
        assert_eq!(route_row("/api/linktest/reports"), Some(RouteClass::Manage));
        assert_eq!(route_row("/api/linktest/report"), Some(RouteClass::Api));
        assert_eq!(route_row("/api/engine/status"), Some(RouteClass::ApiRead));
        assert_eq!(route_row("/api/engine/start"), Some(RouteClass::Manage));
        assert_eq!(route_row("/api/chatsx"), None, "a prefix must end at a path boundary");
    }

    fn on() -> Inner {
        Inner { on: true, pin: "123456".into(), sessions: VecDeque::new(), ips: vec![], tasks: vec![], fails: 0, locks: 0, locked_until: None, ip_tries: Vec::new() }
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
                Pair::Full => "full",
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
    fn a63_off_refuses_and_a_full_house_refuses_newcomers() {
        let t0 = Instant::now();
        let mut l = on();
        l.on = false;
        assert_eq!(l.pair("123456", t0, "", ""), Pair::Off);
        l.on = true;
        let first = match l.pair("123456", t0, "", "10.0.0.200") {
            Pair::Ok(t) => t,
            _ => panic!(),
        };
        for i in 1..MAX_SESSIONS {
            assert_eq!(l.pair("123456", t0, "", &format!("10.0.0.{i}")).clone_kind(), "ok");
        }
        assert_eq!(l.pair("123456", t0, "", "10.0.0.201"), Pair::Full, "a newcomer is refused");
        assert_eq!(l.pair("123456", t0, "", ""), Pair::Full);
        assert_eq!(l.sessions.len(), MAX_SESSIONS);
        assert!(l.session_ok_at(&first, t0), "the oldest device keeps its place");
        // a device that pairs again takes over its own place
        assert_eq!(l.pair("123456", t0, "", "10.0.0.7").clone_kind(), "ok");
        assert_eq!(l.sessions.len(), MAX_SESSIONS);
        assert!(l.session_ok_at(&first, t0));
        // devices silent for a day make room
        assert_eq!(l.pair("123456", t0 + SESSION_IDLE + Duration::from_secs(1), "", "10.0.0.201").clone_kind(), "ok");
        assert_eq!(l.sessions.len(), 1);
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
