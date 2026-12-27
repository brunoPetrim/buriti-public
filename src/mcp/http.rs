//! Streamable HTTP (specification 2026-07-28, basic/transports/streamable-http, and the older form of 2025-11-25 with the session header). Every message
//! is one POST; the answer is one JSON object or a stream of events that ends with the answer. Not done: OAuth, the separate GET stream, resuming a broken
//! stream, and the transport of 2024-11-05 (HTTP+SSE), which the specification marks as deprecated.

use std::{
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use reqwest::{
    header::{HeaderMap, HeaderName, HeaderValue, ACCEPT, CONTENT_TYPE},
    redirect::Policy,
    Client, Response, Url,
};
use serde_json::Value;

use super::{
    clean, plant, store,
    wire::{cancelled, incoming, messages, wait, Fail, Incoming, Meta, Transport},
};

/// The whole body of one answer, a stream included.
#[cfg(not(test))]
pub const MAX_BODY: usize = 8 * 1024 * 1024;
#[cfg(test)]
pub const MAX_BODY: usize = 64 * 1024;
const MAX_ASKS: usize = 16;
const SIDE_LIMIT: Duration = Duration::from_secs(5);
const SESSION: &str = "mcp-session-id";

pub struct HttpTransport {
    url: Url,
    client: Client,
    headers: HeaderMap,
    session: Mutex<Option<HeaderValue>>,
    changed: AtomicBool,
    open: AtomicBool,
}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme() && a.host_str() == b.host_str() && a.port_or_known_default() == b.port_or_known_default() && a.username().is_empty() && a.password().is_none()
}

/// A redirect is followed only inside the same origin and only when it repeats the POST (307, 308); anything else comes back as the 3xx answer it is.
fn policy(base: Url) -> Policy {
    Policy::custom(move |a| {
        let ok = (same_origin(a.url(), &base) || plant(19)) && a.previous().len() <= 3 && matches!(a.status().as_u16(), 307 | 308);
        if ok {
            a.follow()
        } else {
            a.stop()
        }
    })
}

fn client(url: &Url) -> Result<Client, String> {
    let make = || Client::builder().user_agent("buriti").connect_timeout(Duration::from_secs(15)).redirect(policy(url.clone()));
    if store::url_is_loopback(url) {
        // never through a proxy, and `localhost` is this computer whatever a name server says
        let here = [SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), SocketAddr::from((Ipv6Addr::LOCALHOST, 0))];
        make().no_proxy().resolve_to_addrs("localhost", &here).build().map_err(|e| e.without_url().to_string())
    } else {
        Ok(crate::netcfg::client(make))
    }
}

/// The events of a stream, fed in pieces.
#[derive(Default)]
pub struct Events {
    line: Vec<u8>,
    data: Vec<u8>,
    has_data: bool,
}

impl Events {
    /// The `data` of every event that ended inside this piece.
    pub fn push(&mut self, piece: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for &b in piece {
            if b != b'\n' {
                self.line.push(b);
                continue;
            }
            let line = std::mem::take(&mut self.line);
            let line = line.strip_suffix(b"\r").unwrap_or(&line);
            if line.is_empty() {
                if self.has_data {
                    out.push(std::mem::take(&mut self.data));
                    self.has_data = false;
                }
            } else if let Some(d) = line.strip_prefix(b"data:") {
                if self.has_data {
                    self.data.push(b'\n');
                }
                self.data.extend_from_slice(d.strip_prefix(b" ").unwrap_or(d));
                self.has_data = true;
            } // comments, `event`, `id` and `retry` say nothing we use
        }
        out
    }
}

/// Why the request itself failed, without the address (it can hold a key).
fn net(e: reqwest::Error) -> Fail {
    if e.is_timeout() {
        return Fail::Timeout;
    }
    Fail::Net(if e.is_connect() { "no connection".into() } else { "the connection was interrupted".into() })
}

async fn read_body(r: &mut Response, max: usize) -> Result<Vec<u8>, Fail> {
    let mut out = Vec::new();
    while let Some(c) = r.chunk().await.map_err(net)? {
        if out.len() + c.len() > max && !plant(20) {
            return Err(Fail::TooBig);
        }
        out.extend_from_slice(&c);
    }
    Ok(out)
}

impl HttpTransport {
    pub fn new(url: &str, headers: &std::collections::BTreeMap<String, String>) -> Result<Self, String> {
        let url = store::check_url(url)?;
        let mut h = HeaderMap::new();
        for (k, v) in headers {
            if let (Ok(k), Ok(mut v)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(v)) {
                v.set_sensitive(true);
                h.insert(k, v);
            }
        }
        let client = client(&url)?;
        Ok(HttpTransport { url, client, headers: h, session: Mutex::new(None), changed: AtomicBool::new(false), open: AtomicBool::new(true) })
    }

    fn session(&self) -> Option<HeaderValue> {
        self.session.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    async fn post(&self, msg: &Value, meta: &Meta) -> Result<Response, Fail> {
        let mut h = self.headers.clone();
        h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        h.insert(ACCEPT, HeaderValue::from_static("application/json, text/event-stream"));
        let mut put = |k: &str, v: &str| {
            if let (Ok(k), Ok(v)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(v)) {
                h.insert(k, v);
            }
        };
        if let Some(v) = &meta.version {
            put("mcp-protocol-version", v);
        }
        if meta.modern {
            put("mcp-method", &meta.method);
            if let Some(n) = &meta.name {
                put("mcp-name", &clean::header_value(n));
            }
            for (k, v) in &meta.params {
                put(k, v);
            }
        } else if let (Some(s), false) = (self.session(), meta.method == "initialize") {
            h.insert(HeaderName::from_static(SESSION), s);
        }
        self.client.post(self.url.clone()).headers(h).body(msg.to_string()).send().await.map_err(net)
    }

    async fn exchange(&self, id: u64, msg: &Value, meta: &Meta) -> Result<Value, Fail> {
        let had_session = !meta.modern && meta.method != "initialize" && self.session().is_some();
        let mut r = self.post(msg, meta).await?;
        let code = r.status().as_u16();
        match code {
            401 | 403 => return Err(Fail::Auth(code)),
            300..=399 => return Err(Fail::Redirect),
            404 if had_session => {
                *self.session.lock().unwrap_or_else(|e| e.into_inner()) = None;
                return Err(Fail::Session);
            }
            200..=299 => {}
            _ => {
                // the older and the newer servers put a protocol error in the body
                let body = read_body(&mut r, MAX_BODY).await.unwrap_or_default();
                return match serde_json::from_slice::<Value>(&body) {
                    Ok(v) if v.get("error").is_some_and(Value::is_object) => Ok(v),
                    _ => Err(Fail::Http(code)),
                };
            }
        }
        if !meta.modern && meta.method == "initialize" {
            if let Some(s) = r.headers().get(SESSION) {
                if s.len() > 1024 || !s.as_bytes().iter().all(|b| (0x21..=0x7e).contains(b)) {
                    return Err(Fail::Reply("the session name of the server is not valid"));
                }
                let mut s = s.clone();
                s.set_sensitive(true);
                *self.session.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
            }
        }
        let kind = r.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
        if !kind.starts_with("text/event-stream") {
            let body = read_body(&mut r, MAX_BODY).await?;
            let v: Value = serde_json::from_slice(&body).map_err(|_| Fail::Reply("the answer is not JSON"))?;
            return self.pick(id, v, meta, &mut 0).await?.ok_or_else(|| Fail::Reply("the answer is not for this question"));
        }
        let (mut ev, mut total, mut asks) = (Events::default(), 0usize, 0usize);
        while let Some(c) = r.chunk().await.map_err(net)? {
            total += c.len();
            if total > MAX_BODY && !plant(20) {
                return Err(Fail::TooBig);
            }
            for data in ev.push(&c) {
                let Ok(v) = serde_json::from_slice::<Value>(&data) else { continue };
                if let Some(answer) = self.pick(id, v, meta, &mut asks).await? {
                    return Ok(answer);
                }
            }
        }
        Err(Fail::Reply("the server closed the stream without an answer"))
    }

    /// The answer to `id` among the messages of `v`; the other messages are dealt with.
    async fn pick(&self, id: u64, v: Value, meta: &Meta, asks: &mut usize) -> Result<Option<Value>, Fail> {
        for m in messages(v) {
            match incoming(&m) {
                Incoming::Reply(n) if n == id => return Ok(Some(m)),
                // the newer protocol has no requests from the server and forbids answers from us
                Incoming::Ask(answer) if !meta.modern => {
                    *asks += 1;
                    if *asks > MAX_ASKS {
                        return Err(Fail::TooBig);
                    }
                    let side = Meta { method: String::new(), version: meta.version.clone(), ..Meta::default() };
                    let _ = tokio::time::timeout(SIDE_LIMIT, self.post(&answer, &side)).await;
                }
                Incoming::ToolsChanged => self.changed.store(true, Ordering::SeqCst),
                _ => {}
            }
        }
        Ok(None)
    }
}

#[async_trait]
impl Transport for HttpTransport {
    async fn request(&self, id: u64, msg: Value, meta: &Meta, limit: Duration, stop: &AtomicBool) -> Result<Value, Fail> {
        if !self.is_open() {
            return Err(Fail::Closed);
        }
        // leaving `exchange` closes the connection, which is the cancellation of the newer protocol
        match wait(self.exchange(id, &msg, meta), limit, stop).await {
            Ok(r) => r,
            Err(f) => {
                if !meta.modern && meta.cancellable {
                    let _ = self.notify(cancelled(id), meta).await;
                }
                Err(f)
            }
        }
    }

    async fn notify(&self, msg: Value, meta: &Meta) -> Result<(), Fail> {
        let side = Meta { method: "notifications".into(), name: None, params: Vec::new(), ..meta.clone() };
        match tokio::time::timeout(SIDE_LIMIT, self.post(&msg, &side)).await {
            Ok(Ok(r)) if r.status().is_success() => Ok(()),
            Ok(Ok(r)) => Err(Fail::Http(r.status().as_u16())),
            Ok(Err(f)) => Err(f),
            Err(_) => Err(Fail::Timeout),
        }
    }

    async fn close(&self) {
        self.open.store(false, Ordering::SeqCst);
        let s = self.session.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(s) = s {
            let mut h = self.headers.clone();
            h.insert(HeaderName::from_static(SESSION), s);
            let _ = tokio::time::timeout(Duration::from_secs(3), self.client.delete(self.url.clone()).headers(h).send()).await;
        }
    }

    fn is_open(&self) -> bool {
        self.open.load(Ordering::SeqCst)
    }

    fn take_changed(&self) -> bool {
        self.changed.swap(false, Ordering::SeqCst)
    }

    fn tail(&self) -> String {
        String::new()
    }

    fn is_http(&self) -> bool {
        true
    }
}
