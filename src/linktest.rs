//! Link test between this computer and another computer of the private network that runs Buriti with the network access on
//! (A22 item 75, first small task of the "several machines" plan): round-trip time and throughput, in plain words.
//!
//! Nothing here opens a port. The other computer answers three tiny routes of the normal `/api`, which the network gate
//! already protects: a paired session token is needed for every one of them (the same PIN, the same revocation as everything
//! else, D222/D230/D233):
//! - `GET  /api/linktest/ping`            a few bytes back (round-trip time)
//! - `GET  /api/linktest/down?bytes=N`    N bytes back, N at most `MAX_PROBE_BYTES`
//! - `POST /api/linktest/up`              a body of at most `MAX_PROBE_BYTES`; the answer says how many bytes arrived
//!
//! The owner starts a test with `POST /api/linktest/run {"host","port","pin"}` on this computer (loopback owner only: the gate
//! lists the path as a management path and the handler checks again). This server pairs with the other one using its PIN,
//! measures with fixed sizes and fixed numbers of rounds (the caller cannot choose them), under a total time limit, and tells the
//! verdict. The target must be a private network address (never a public one, never a name), so the route cannot be used to make
//! this computer call the Internet. The session that the test makes appears in the other computer's list of devices as "Buriti".
//!
//! The verdict is ONE pure function (`verdict`); its thresholds come from the arithmetic of the plan: in a pipeline split the
//! hidden vector of each token (4096 floats of 4 bytes = 16 KB for an 8B model) crosses the link, so the round trip decides how
//! fast tokens come out one by one, and the throughput decides how long a long prompt takes to cross.

use std::{
    net::Ipv4Addr,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Query},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{errcode::coded, errcode::coded_owned, server::Shared};

type ApiErr = (StatusCode, String);

/// Size of one probe in each direction (256 KB, as the plan says).
pub const PROBE_BYTES: usize = 256 * 1024;
/// Hard cap of what the other computer serves or accepts in one request (1 MiB): a paired device cannot make it send or read more.
pub const MAX_PROBE_BYTES: usize = 1024 * 1024;
/// Number of small round-trip probes and of bulk rounds in each direction.
pub const PING_ROUNDS: usize = 8;
pub const BULK_ROUNDS: usize = 3;
/// One request, and the whole test.
const REQ_TIMEOUT: Duration = Duration::from_secs(6);
const TOTAL_TIMEOUT: Duration = Duration::from_secs(30);
/// Hidden vector of one token of an 8B model, in bytes (4096 floats of 4 bytes): what crosses the link per token in a pipeline split.
pub const HIDDEN_BYTES_PER_TOKEN: f64 = 16384.0;
/// A prompt of this many tokens is the example in the verdict.
pub const PROMPT_TOKENS: f64 = 1000.0;

/// Test-only planted defects (BURITI_PLANT_A22_LINKTEST=<n>), to prove that the checks have teeth. Always false outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A22_LINKTEST").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the verdict (pure)

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Good = 0,
    Usable = 1,
    Poor = 2,
}

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Good => "good",
            Level::Usable => "usable",
            Level::Poor => "poor",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    /// the worse of the two below
    pub level: Level,
    pub rtt: Level,
    pub speed: Level,
    /// seconds for a prompt of 1,000 tokens to cross the link (hidden vectors, this computer to the other one)
    pub prompt_secs: f64,
    /// tokens per second that the link alone allows when the answer is made one token at a time through one cut
    pub link_tps: f64,
}

/// Round trip: up to 5 ms good, up to 30 ms usable (fine for a prompt, slow for generation), above 30 ms poor.
/// A number that is not finite or negative counts as poor.
pub fn rtt_level(rtt_ms: f64) -> Level {
    let good_to = if plant(2) { 50.0 } else { 5.0 };
    if !rtt_ms.is_finite() || rtt_ms < 0.0 {
        Level::Poor
    } else if rtt_ms <= good_to {
        Level::Good
    } else if rtt_ms <= 30.0 {
        Level::Usable
    } else {
        Level::Poor
    }
}

/// Throughput of the slower direction, in Mbit/s: 100 or more good, 10 up to 100 usable (long prompts are slow), under 10 poor.
pub fn speed_level(mbps: f64) -> Level {
    if !mbps.is_finite() || mbps <= 0.0 {
        Level::Poor
    } else if mbps >= 100.0 {
        Level::Good
    } else if mbps >= 10.0 {
        Level::Usable
    } else {
        Level::Poor
    }
}

/// The ONE place where the numbers become a verdict. `up_mbps` is this computer towards the other one (the direction the hidden
/// vectors of a prompt travel); the slower of the two directions decides the speed level.
pub fn verdict(rtt_ms: f64, down_mbps: f64, up_mbps: f64) -> Verdict {
    let rtt = rtt_level(rtt_ms);
    let slow = if plant(5) { up_mbps } else { down_mbps.min(up_mbps) };
    let speed = speed_level(slow);
    let level = rtt.max(speed);
    let (prompt_secs, link_tps) = if rtt_ms.is_finite() && rtt_ms >= 0.0 && up_mbps.is_finite() && up_mbps > 0.0 {
        let per_token_s = rtt_ms / 1000.0 + HIDDEN_BYTES_PER_TOKEN * 8.0 / (up_mbps * 1e6);
        (rtt_ms / 1000.0 + HIDDEN_BYTES_PER_TOKEN * PROMPT_TOKENS * 8.0 / (up_mbps * 1e6), 1.0 / per_token_s)
    } else {
        (f64::INFINITY, 0.0)
    };
    Verdict { level, rtt, speed, prompt_secs, link_tps }
}

/// Mbit/s of `bytes` moved in `secs` (0 when the time is not positive).
pub fn mbps(bytes: usize, secs: f64) -> f64 {
    if secs > 0.0 && secs.is_finite() {
        bytes as f64 * 8.0 / secs / 1e6
    } else {
        0.0
    }
}

/// Median of the samples (mean of the two middle ones when even); NaN when empty.
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

// ------------------------------------------------------------------------------------------------ routes

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/linktest/ping", get(ping))
        .route("/linktest/down", get(down))
        .route("/linktest/up", post(up).layer(DefaultBodyLimit::max(MAX_PROBE_BYTES)))
        .route("/linktest/run", post(run))
        // A35-BTN: a paired device sends the numbers it measured towards this computer; the owner reads them
        .route("/linktest/report", post(report))
        .route("/linktest/reports", get(reports))
}

// ------------------------------------------------------------------------------------------------ measured BY a device (A35-BTN)

/// Planted defects of the report routes (BURITI_PLANT_A35_BTN=<n>): 1 size cap off, 2 any caller (also the owner) may report,
/// 3 numbers not range-checked, 4 the list is open to a device of the network, 5 devices that left stay in the list, 6 a report
/// replaces the reports of the other devices. Always false outside tests.
#[cfg(test)]
pub(crate) fn plant_btn(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A35_BTN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant_btn(_n: u32) -> bool {
    false
}

/// A report is a few numbers: anything bigger is refused (the real one is about 100 bytes).
pub const MAX_REPORT_BODY: usize = 1024;
/// At most this many devices keep a report (the gate itself keeps 50 sessions).
pub const MAX_REPORTS: usize = 50;
/// Upper bounds of what a browser can honestly measure; a number above them is a mistake or an attack.
pub const MAX_REPORT_RTT_MS: f64 = 60_000.0;
pub const MAX_REPORT_MBPS: f64 = 100_000.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub device: String,
    /// seconds since the Unix epoch
    pub at: u64,
    pub rtt_ms: f64,
    pub down_mbps: f64,
    pub up_mbps: f64,
}

/// In memory only, never written anywhere; the entries of devices that are no longer paired are dropped when the list is read.
static REPORTS: std::sync::Mutex<Vec<Report>> = std::sync::Mutex::new(Vec::new());

fn reports_lock() -> std::sync::MutexGuard<'static, Vec<Report>> {
    REPORTS.lock().unwrap_or_else(|e| e.into_inner())
}

fn report_bad() -> ApiErr {
    (StatusCode::BAD_REQUEST, coded("err_linktest_report_bad", &[], "The link measurement is not valid."))
}

/// `{"rtt_ms","down_mbps","up_mbps"}` with finite numbers inside the bounds above. Anything else is refused.
pub fn parse_report(body: &[u8]) -> Result<(f64, f64, f64), ApiErr> {
    let v: Value = serde_json::from_slice(body).map_err(|_| report_bad())?;
    let num = |k: &str, max: f64| -> Result<f64, ApiErr> {
        let x = v.get(k).and_then(Value::as_f64).ok_or_else(report_bad)?;
        if !x.is_finite() || (!plant_btn(3) && !(0.0..=max).contains(&x)) {
            return Err(report_bad());
        }
        Ok(x)
    };
    Ok((num("rtt_ms", MAX_REPORT_RTT_MS)?, num("down_mbps", MAX_REPORT_MBPS)?, num("up_mbps", MAX_REPORT_MBPS)?))
}

/// One report per device (a new one replaces the old one of the SAME device), the oldest dropped past the cap.
pub fn upsert(list: &mut Vec<Report>, r: Report) {
    if plant_btn(6) {
        list.clear(); // planted: one device's report wipes the others
    } else {
        list.retain(|x| x.device != r.device);
    }
    list.push(r);
    while list.len() > MAX_REPORTS {
        list.remove(0);
    }
}

/// The words-and-levels object of a measurement (the same fields as the owner's run, so one piece of page code describes both).
pub fn result_json(rtt_ms: f64, down_mbps: f64, up_mbps: f64) -> Value {
    let v = verdict(rtt_ms, down_mbps, up_mbps);
    json!({
        "ok": true,
        "rtt_ms": round1(rtt_ms),
        "down_mbps": round1(down_mbps),
        "up_mbps": round1(up_mbps),
        "level": v.level.name(),
        "rtt_level": v.rtt.name(),
        "speed_level": v.speed.name(),
        "prompt_secs": if v.prompt_secs.is_finite() { round1(v.prompt_secs) } else { 0.0 },
        "link_tps": round1(v.link_tps),
    })
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `POST /api/linktest/report`: only a device paired through the network access (the gate wrote its id in a header the client cannot
/// set). The numbers are checked, the verdict is made here (the client's own words are never trusted) and the answer carries it.
async fn report(headers: HeaderMap, body: Bytes) -> Result<Json<Value>, ApiErr> {
    let id = crate::stage_service::device_of(&headers);
    let paired = crate::lan::from_network(&headers) && id != "local" && crate::lan::device_alive(&id);
    if !paired && !plant_btn(2) {
        return Err((StatusCode::FORBIDDEN, coded("err_linktest_report_device", &[], "Only a device paired through the network access can send its link measurement.")));
    }
    if body.len() > MAX_REPORT_BODY && !plant_btn(1) {
        return Err((StatusCode::PAYLOAD_TOO_LARGE, coded("err_linktest_report_bad", &[], "The link measurement is not valid.")));
    }
    let (rtt, down, up) = parse_report(&body)?;
    upsert(&mut reports_lock(), Report { device: id, at: now_secs(), rtt_ms: rtt, down_mbps: down, up_mbps: up });
    Ok(Json(result_json(rtt, down, up)))
}

/// `GET /api/linktest/reports`: the owner's computer only; the reports of the devices that are still paired.
async fn reports(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    if crate::lan::from_network(&headers) && !plant_btn(4) {
        return Err((StatusCode::FORBIDDEN, coded("err_linktest_owner", &[], "The link test can only be started on the computer that runs Buriti.")));
    }
    let mut list = reports_lock();
    if !plant_btn(5) {
        list.retain(|r| crate::lan::device_alive(&r.device));
    }
    let out: Vec<Value> = list
        .iter()
        .map(|r| {
            let mut o = result_json(r.rtt_ms, r.down_mbps, r.up_mbps);
            o["device"] = json!(r.device);
            o["at"] = json!(r.at);
            o
        })
        .collect();
    Ok(Json(json!({ "reports": out })))
}

async fn ping() -> Response {
    ([(header::CACHE_CONTROL, "no-store")], "pong").into_response()
}

/// The bytes of a probe: a pattern that does not compress to nothing (nothing in the program compresses it, but a proxy might).
fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i.wrapping_mul(31) % 251) as u8).collect()
}

async fn down(Query(q): Query<std::collections::HashMap<String, String>>) -> Result<Response, ApiErr> {
    let n = match q.get("bytes") {
        None => PROBE_BYTES,
        Some(s) => s.trim().parse::<usize>().ok().filter(|n| *n > 0).ok_or_else(size_err)?,
    };
    if n > MAX_PROBE_BYTES && !plant(1) {
        return Err(size_err());
    }
    Ok(([(header::CONTENT_TYPE, "application/octet-stream"), (header::CACHE_CONTROL, "no-store")], pattern(n)).into_response())
}

fn size_err() -> ApiErr {
    (StatusCode::BAD_REQUEST, coded_owned("err_linktest_size", vec![(MAX_PROBE_BYTES / 1024).to_string()], format!("The link test asks for 1 to {} KB at a time.", MAX_PROBE_BYTES / 1024)))
}

async fn up(body: Bytes) -> Json<Value> {
    let n = if plant(7) { body.len().saturating_sub(1) } else { body.len() };
    Json(json!({ "received": n }))
}

// ------------------------------------------------------------------------------------------------ the owner's test

static BUSY: AtomicBool = AtomicBool::new(false);

/// Frees the "one test at a time" flag on every way out of a test (also when the future is dropped).
struct Busy;

impl Busy {
    fn take() -> Option<Busy> {
        BUSY.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).ok().map(|_| Busy)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        if !plant(6) {
            BUSY.store(false, Ordering::SeqCst);
        }
    }
}

#[derive(Deserialize)]
struct RunReq {
    host: String,
    #[serde(default)]
    port: Option<u16>,
    pin: String,
}

fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(4) {
        return Err((StatusCode::FORBIDDEN, coded("err_linktest_owner", &[], "The link test can only be started on the computer that runs Buriti.")));
    }
    Ok(())
}

/// Where the test may go: a private network address and a real port. Never a name, never a public address.
pub fn target(host: &str, port: Option<u16>) -> Result<(Ipv4Addr, u16), ApiErr> {
    let bad = || (StatusCode::BAD_REQUEST, coded("err_linktest_addr", &[], "Type the private network address of the other computer (for example 192.168.1.20) and its port."));
    let ip: Ipv4Addr = host.trim().parse().map_err(|_| bad())?;
    let port = port.unwrap_or(crate::config::DEFAULT_WEB_PORT);
    if port == 0 || !(crate::lan::link_target_ok(ip) || plant(3)) {
        return Err(bad());
    }
    Ok((ip, port))
}

async fn run(headers: HeaderMap, Json(req): Json<RunReq>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let pin = req.pin.trim().to_string();
    if pin.is_empty() || pin.len() > 16 {
        return Err((StatusCode::BAD_REQUEST, coded("err_linktest_pin", &[], "The PIN shown on the other computer is wrong.")));
    }
    let (ip, port) = target(&req.host, req.port)?;
    let _busy = Busy::take().ok_or_else(|| (StatusCode::CONFLICT, coded("err_linktest_busy", &[], "A link test is already running. Wait for it to finish.")))?;
    let addr = format!("{ip}:{port}");
    match tokio::time::timeout(TOTAL_TIMEOUT, measure(&addr, &pin)).await {
        Ok(r) => r.map(Json),
        Err(_) => Err((StatusCode::GATEWAY_TIMEOUT, coded_owned("err_linktest_unreachable", vec![addr.clone()], format!("The other computer at {addr} did not answer in time.")))),
    }
}

fn unreachable(addr: &str) -> ApiErr {
    (StatusCode::BAD_GATEWAY, coded_owned("err_linktest_unreachable", vec![addr.to_string()], format!("The other computer at {addr} did not answer in time.")))
}

fn not_buriti(addr: &str) -> ApiErr {
    (StatusCode::BAD_GATEWAY, coded_owned("err_linktest_notburiti", vec![addr.to_string()], format!("The computer at {addr} answered, but it does not look like Buriti with the network access on.")))
}

fn refused(addr: &str) -> ApiErr {
    (StatusCode::BAD_GATEWAY, coded_owned("err_linktest_refused", vec![addr.to_string()], format!("The computer at {addr} stopped accepting the test (the network access was switched off or this device was disconnected).")))
}

/// Pairs with the other computer, measures, and returns the answer for the screen.
async fn measure(addr: &str, pin: &str) -> Result<Value, ApiErr> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(REQ_TIMEOUT)
        .user_agent("buriti-linktest")
        .build()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let base = format!("http://{addr}");
    // 1. pair with the PIN of the other computer (the same door as any browser)
    let r = client.post(format!("{base}/api/lan/pair")).json(&json!({ "pin": pin })).send().await.map_err(|_| unreachable(addr))?;
    match r.status().as_u16() {
        200 => {}
        401 => return Err((StatusCode::FORBIDDEN, coded("err_linktest_pin", &[], "The PIN shown on the other computer is wrong."))),
        429 => return Err((StatusCode::TOO_MANY_REQUESTS, coded("err_linktest_locked", &[], "The other computer locked pairing after wrong PINs. Wait 30 seconds."))),
        503 => return Err((StatusCode::SERVICE_UNAVAILABLE, coded("err_linktest_full", &[], "Too many devices are connected to the other computer. Disconnect one in its network window."))),
        403 => return Err((StatusCode::CONFLICT, coded_owned("err_linktest_off", vec![addr.to_string()], format!("The network access is off on the computer at {addr}. Switch it on there first.")))),
        _ => return Err(not_buriti(addr)),
    }
    let token = r.json::<Value>().await.ok().and_then(|v| v["token"].as_str().map(str::to_string)).filter(|t| !t.is_empty()).ok_or_else(|| not_buriti(addr))?;
    // 2. round trip: several tiny requests, the median (the first one also opens the connection, so it is a warm-up and not counted)
    let get = |path: String| {
        let c = client.clone();
        let t = token.clone();
        let u = format!("{base}{path}");
        async move { c.get(u).header("X-Buriti-Token", t).send().await }
    };
    let mut rtts: Vec<f64> = Vec::new();
    for i in 0..=PING_ROUNDS {
        let t0 = Instant::now();
        let r = get("/api/linktest/ping".to_string()).await.map_err(|_| unreachable(addr))?;
        match r.status().as_u16() {
            200 => {}
            401 => return Err(refused(addr)),
            _ => return Err(not_buriti(addr)),
        }
        let _ = r.bytes().await.map_err(|_| unreachable(addr))?;
        if i > 0 {
            rtts.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let rtt = median(&rtts);
    // 3. download: the other computer sends PROBE_BYTES, the best of a few rounds (the slowest rounds are noise from Wi-Fi)
    let mut down_best = 0.0f64;
    for _ in 0..BULK_ROUNDS {
        let t0 = Instant::now();
        let r = get(format!("/api/linktest/down?bytes={PROBE_BYTES}")).await.map_err(|_| unreachable(addr))?;
        if r.status().as_u16() == 401 {
            return Err(refused(addr));
        }
        if r.status().as_u16() != 200 {
            return Err(not_buriti(addr));
        }
        let b = r.bytes().await.map_err(|_| unreachable(addr))?;
        if b.len() != PROBE_BYTES {
            return Err(not_buriti(addr));
        }
        down_best = down_best.max(mbps(b.len(), t0.elapsed().as_secs_f64()));
    }
    // 4. upload
    let payload = pattern(PROBE_BYTES);
    let mut up_best = 0.0f64;
    for _ in 0..BULK_ROUNDS {
        let t0 = Instant::now();
        let r = client.post(format!("{base}/api/linktest/up")).header("X-Buriti-Token", &token).body(payload.clone()).send().await.map_err(|_| unreachable(addr))?;
        if r.status().as_u16() == 401 {
            return Err(refused(addr));
        }
        if r.status().as_u16() != 200 {
            return Err(not_buriti(addr));
        }
        let got = r.json::<Value>().await.ok().and_then(|v| v["received"].as_u64()).ok_or_else(|| not_buriti(addr))?;
        if got as usize != PROBE_BYTES {
            return Err(not_buriti(addr));
        }
        up_best = up_best.max(mbps(PROBE_BYTES, t0.elapsed().as_secs_f64()));
    }
    let v = verdict(rtt, down_best, up_best);
    Ok(json!({
        "ok": true,
        "address": addr,
        "rtt_ms": round1(rtt),
        "down_mbps": round1(down_best),
        "up_mbps": round1(up_best),
        "level": v.level.name(),
        "rtt_level": v.rtt.name(),
        "speed_level": v.speed.name(),
        "prompt_secs": if v.prompt_secs.is_finite() { round1(v.prompt_secs) } else { 0.0 },
        "link_tps": round1(v.link_tps),
        "probe_kb": PROBE_BYTES / 1024,
        "rounds": PING_ROUNDS,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtt_thresholds_are_the_plan() {
        // up to 5 ms good, up to 30 ms usable, above poor (boundaries belong to the better class)
        for (ms, want) in [(0.0, Level::Good), (0.4, Level::Good), (5.0, Level::Good), (5.01, Level::Usable), (12.0, Level::Usable), (30.0, Level::Usable), (30.01, Level::Poor), (250.0, Level::Poor)] {
            assert_eq!(rtt_level(ms), want, "{ms} ms");
        }
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(rtt_level(bad), Level::Poor, "{bad}");
        }
    }

    #[test]
    fn speed_thresholds_are_the_plan() {
        for (m, want) in [(900.0, Level::Good), (100.0, Level::Good), (99.9, Level::Usable), (10.0, Level::Usable), (9.9, Level::Poor), (0.5, Level::Poor), (0.0, Level::Poor)] {
            assert_eq!(speed_level(m), want, "{m} Mbit/s");
        }
        for bad in [f64::NAN, f64::INFINITY, -5.0] {
            assert_eq!(speed_level(bad), Level::Poor, "{bad}");
        }
    }

    #[test]
    fn the_verdict_is_the_worse_of_the_two_and_uses_the_slower_direction() {
        let v = verdict(2.0, 400.0, 300.0);
        assert_eq!((v.level, v.rtt, v.speed), (Level::Good, Level::Good, Level::Good));
        // good cable: the link alone allows far more than a model produces; prompt of 1,000 tokens crosses in well under a second
        assert!(v.prompt_secs < 1.0 && v.link_tps > 100.0, "{v:?}");
        // fast but far: the round trip decides
        let v = verdict(20.0, 900.0, 900.0);
        assert_eq!((v.level, v.rtt, v.speed), (Level::Usable, Level::Usable, Level::Good));
        // low round trip but a slow upload: the slower direction decides, even if the download is fast
        let v = verdict(2.0, 500.0, 8.0);
        assert_eq!((v.level, v.speed), (Level::Poor, Level::Poor));
        let v = verdict(2.0, 8.0, 500.0);
        assert_eq!((v.level, v.speed), (Level::Poor, Level::Poor));
        // 100 Mbit/s Wi-Fi: usable, and the arithmetic of the plan (16 MB of hidden vectors for 1,000 tokens, about 1.3 s)
        let v = verdict(3.0, 60.0, 60.0);
        assert_eq!((v.level, v.speed), (Level::Usable, Level::Usable));
        assert!((v.prompt_secs - (0.003 + 16384.0 * 1000.0 * 8.0 / 60e6)).abs() < 1e-9, "{}", v.prompt_secs);
        // a bad round trip is poor even on a fast link
        assert_eq!(verdict(80.0, 900.0, 900.0).level, Level::Poor);
        // nothing measured: poor, no division by zero
        let v = verdict(f64::NAN, 0.0, 0.0);
        assert_eq!(v.level, Level::Poor);
        assert_eq!(v.link_tps, 0.0);
        assert!(v.prompt_secs.is_infinite());
    }

    #[test]
    fn link_tps_follows_the_round_trip_and_the_hidden_vector() {
        // 10 ms round trip and a fast link: about 100 tokens per second at most, a bit less from the 16 KB transfer
        let v = verdict(10.0, 1000.0, 1000.0);
        assert!(v.link_tps < 100.0 && v.link_tps > 90.0, "{}", v.link_tps);
        // 1 ms: ten times better
        assert!(verdict(1.0, 1000.0, 1000.0).link_tps > 500.0);
    }

    #[test]
    fn mbps_and_median() {
        assert!((mbps(1_250_000, 1.0) - 10.0).abs() < 1e-9);
        assert_eq!(mbps(1000, 0.0), 0.0);
        assert_eq!(mbps(1000, f64::NAN), 0.0);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(median(&[7.0]), 7.0);
        assert!(median(&[]).is_nan());
        // an outlier does not move the median (the reason to use it for the round trip)
        assert_eq!(median(&[1.0, 1.1, 0.9, 1.0, 400.0]), 1.0);
    }

    #[test]
    fn the_target_is_a_private_address_with_a_port() {
        assert_eq!(target("192.168.1.20", None).unwrap(), (Ipv4Addr::new(192, 168, 1, 20), crate::config::DEFAULT_WEB_PORT));
        assert_eq!(target(" 10.0.0.5 ", Some(9000)).unwrap().1, 9000);
        for bad in ["8.8.8.8", "203.0.113.9", "0.0.0.0", "my-pc.local", "192.168.1.20:8421", "http://192.168.1.20", "", "192.168.1", "::1"] {
            assert!(target(bad, None).is_err(), "{bad:?}");
        }
        assert!(target("192.168.1.20", Some(0)).is_err());
    }

    #[test]
    fn a_device_report_is_checked_number_by_number() {
        let ok = parse_report(br#"{"rtt_ms":3.5,"down_mbps":240.0,"up_mbps":180}"#).unwrap();
        assert_eq!(ok, (3.5, 240.0, 180.0));
        assert_eq!(parse_report(br#"{"rtt_ms":0,"down_mbps":0,"up_mbps":0}"#).unwrap(), (0.0, 0.0, 0.0));
        for bad in [
            &br#"{"rtt_ms":-1,"down_mbps":10,"up_mbps":10}"#[..],
            br#"{"rtt_ms":60001,"down_mbps":10,"up_mbps":10}"#,
            br#"{"rtt_ms":1,"down_mbps":100001,"up_mbps":10}"#,
            br#"{"rtt_ms":1,"down_mbps":10,"up_mbps":-0.5}"#,
            br#"{"rtt_ms":1e300,"down_mbps":10,"up_mbps":10}"#,
            br#"{"rtt_ms":"1","down_mbps":10,"up_mbps":10}"#,
            br#"{"rtt_ms":1,"down_mbps":10}"#,
            br#"{"rtt_ms":null,"down_mbps":10,"up_mbps":10}"#,
            b"[]",
            b"not json",
            b"",
        ] {
            assert!(parse_report(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn a_report_replaces_only_the_same_device_and_the_list_is_capped() {
        let r = |d: &str, rtt: f64| Report { device: d.to_string(), at: 1, rtt_ms: rtt, down_mbps: 10.0, up_mbps: 10.0 };
        let mut l = Vec::new();
        upsert(&mut l, r("a", 1.0));
        upsert(&mut l, r("b", 2.0));
        upsert(&mut l, r("a", 3.0));
        assert_eq!(l.len(), 2);
        assert!(l.iter().any(|x| x.device == "b" && x.rtt_ms == 2.0));
        assert!(l.iter().any(|x| x.device == "a" && x.rtt_ms == 3.0));
        for i in 0..(MAX_REPORTS + 10) {
            upsert(&mut l, r(&format!("d{i}"), 1.0));
        }
        assert_eq!(l.len(), MAX_REPORTS);
        assert!(l.iter().any(|x| x.device == format!("d{}", MAX_REPORTS + 9)), "the newest stays");
        assert!(!l.iter().any(|x| x.device == "a"), "the oldest went");
    }

    #[test]
    fn the_report_answer_has_the_fields_of_the_owners_run() {
        let v = result_json(2.0, 400.0, 300.0);
        for k in ["ok", "rtt_ms", "down_mbps", "up_mbps", "level", "rtt_level", "speed_level", "prompt_secs", "link_tps"] {
            assert!(v.get(k).is_some(), "{k}");
        }
        assert_eq!(v["level"], "good");
        assert_eq!(result_json(80.0, 900.0, 900.0)["level"], "poor");
        assert_eq!(result_json(2.0, 8.0, 500.0)["speed_level"], "poor");
    }

    #[test]
    fn the_peer_pattern_has_the_requested_size() {
        for n in [1usize, 255, PROBE_BYTES] {
            assert_eq!(pattern(n).len(), n);
        }
        let p = pattern(1000);
        assert!(p.iter().any(|b| *b != p[0]), "not constant");
    }
}
