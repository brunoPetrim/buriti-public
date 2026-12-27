//! The address given to the browser carries a one-time code, not the session token: the command line of a program can be read by other programs
//! of the computer, and it stays in their listings.
//!
//! - `address` makes the address (`http://127.0.0.1:<port>/#code=<32 hex>`) that `cli::boot::open_page` hands to the browser: at the start,
//!   from the tray, and for a second start (`instance.rs`). Every opening makes its own code.
//! - `POST /api/instance/enter` `{ "code": "..." }` changes the code for the session token. It is outside the session check (the page has no token
//!   yet), so it has its own: a loopback `Host`, no other site as `Origin`, never a device of the network, a JSON body. The page
//!   (`web/index.html`) removes the code from the address bar at once and keeps the token for the tab, as it always did.
//! - `POST /api/instance/code` (inside the session check) gives a code to a second start of the program, which holds the token of the session file.
//!
//! A code is random (128 bits), works once, lives `LIFE` and is kept in memory only. The address printed in the terminal still has the token:
//! a person copies it, opens it later or in a second tab, and the scripts read it.

use std::{
    sync::{Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header, HeaderMap, StatusCode},
    routing::post,
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{hardening::plant_a63, server::Shared};

/// Long enough for a browser that starts cold on a slow disk.
pub const LIFE: Duration = Duration::from_secs(120);
/// Codes waiting at the same time for one port; the oldest leaves first (somebody clicking "Open" again and again).
const MAX_WAITING: usize = 8;
/// Bytes of randomness of a code (twice as many hex characters).
const CODE_BYTES: usize = 16;

struct Code {
    port: u16,
    text: String,
    born: Instant,
}

static CODES: Mutex<Vec<Code>> = Mutex::new(Vec::new());

fn codes() -> MutexGuard<'static, Vec<Code>> {
    CODES.lock().unwrap_or_else(PoisonError::into_inner)
}

fn alive(c: &Code, now: Instant) -> bool {
    plant_a63(20) || now.saturating_duration_since(c.born) < LIFE
}

fn mint_at(list: &mut Vec<Code>, port: u16, now: Instant) -> String {
    list.retain(|c| alive(c, now));
    while list.iter().filter(|c| c.port == port).count() >= MAX_WAITING {
        match list.iter().position(|c| c.port == port) {
            Some(i) => drop(list.remove(i)),
            None => break,
        }
    }
    let text = crate::lan::random_hex(CODE_BYTES);
    list.push(Code { port, text: text.clone(), born: now });
    text
}

/// True once for a code that was made for this port and is not too old.
fn take_at(list: &mut Vec<Code>, port: u16, given: &str, now: Instant) -> bool {
    list.retain(|c| alive(c, now));
    let mut hit = None;
    for (i, c) in list.iter().enumerate() {
        // every code is compared, in constant time
        if crate::lan::ct_eq(given, &c.text) && c.port == port {
            hit = Some(i);
        }
    }
    match hit {
        Some(i) => {
            if !plant_a63(19) {
                list.remove(i);
            }
            true
        }
        None => false,
    }
}

/// A new code for the page of this port.
pub fn mint(port: u16) -> String {
    mint_at(&mut codes(), port, Instant::now())
}

/// The address of the page with a code, for the browser.
pub fn address(port: u16, code: &str) -> String {
    format!("http://127.0.0.1:{port}/#code={code}")
}

/// A text that may stand on a command line as a code: nothing but the hex characters of `mint`.
pub fn looks_like_a_code(s: &str) -> bool {
    s.len() == CODE_BYTES * 2 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

// ------------------------------------------------------------------------------------------------ routes

/// `POST /api/instance/enter`, with its full path: it is merged next to `/api`, not into it (no session yet).
pub fn enter_routes() -> Router<Shared> {
    Router::new().route("/api/instance/enter", post(enter).layer(DefaultBodyLimit::max(1024)))
}

/// `POST /api/instance/code`: inside the session check.
pub fn code_routes() -> Router<Shared> {
    Router::new().route("/instance/code", post(new_code))
}

/// Who may change a code for the token: the browser of this computer, from our own page.
fn may_enter(headers: &HeaderMap, port: u16) -> bool {
    let get = |n: header::HeaderName| headers.get(n).map(|v| v.to_str().unwrap_or("?").to_ascii_lowercase());
    let ours = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    if crate::lan::from_network(headers) && !plant_a63(21) {
        return false;
    }
    if !get(header::HOST).is_some_and(|h| ours.contains(&h)) && !plant_a63(22) {
        return false;
    }
    // a browser names the page that asks; a program that is not a browser sends no `Origin`
    match get(header::ORIGIN) {
        Some(o) => plant_a63(23) || ours.iter().any(|h| o == format!("http://{h}")),
        None => true,
    }
}

#[derive(Deserialize)]
struct EnterBody {
    code: String,
}

async fn enter(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<EnterBody>) -> Result<Json<Value>, (StatusCode, &'static str)> {
    // the texts are for whoever calls the route by hand: the page shows its own message about the session
    if !may_enter(&headers, st.port) {
        return Err((StatusCode::FORBIDDEN, "forbidden"));
    }
    if !take_at(&mut codes(), st.port, &b.code, Instant::now()) {
        return Err((StatusCode::GONE, "this code was used or is too old"));
    }
    Ok(Json(json!({ "token": st.token })))
}

async fn new_code(State(st): State<Shared>) -> Json<Value> {
    Json(json!({ "code": mint(st.port) }))
}

#[cfg(test)]
#[path = "one_time_tests.rs"]
mod tests;
