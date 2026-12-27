//! The HTTP client of the CLI: finds the running instance and talks to its `/api` with the session token.
//!
//! The session token is random at every start and used to live only in the URL the instance prints. The instance now also writes it
//! (and its port and pid) to `cli-session-<port>.json` in the same private folder as the API key (`config::write_private`: 0600 on
//! Unix, the user profile on Windows), and deletes it on a clean exit. It is never put on a command line or in an environment
//! variable, and a stale file does no harm: the next start of that port overwrites it and a dead token is refused (exit code 3).

use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{json, Value};

use super::ctx::CliError;
use crate::config::{Paths, DEFAULT_WEB_PORT};

/// The private folder of the session files: the one of the API key.
pub fn session_dir(paths: &Paths) -> std::path::PathBuf {
    paths.key_file().parent().map(|d| d.to_path_buf()).unwrap_or_else(|| paths.home.clone())
}

pub fn session_path(dir: &std::path::Path, port: u16) -> std::path::PathBuf {
    dir.join(format!("cli-session-{port}.json"))
}

pub fn session_file(paths: &Paths, port: u16) -> std::path::PathBuf {
    session_path(&session_dir(paths), port)
}

pub fn write_session(paths: &Paths, port: u16, token: &str) -> Result<(), String> {
    write_session_in(&session_dir(paths), port, token)
}

pub fn write_session_in(dir: &std::path::Path, port: u16, token: &str) -> Result<(), String> {
    let body = json!({ "port": port, "pid": std::process::id(), "token": token }).to_string();
    crate::config::write_private(&session_path(dir, port), body.as_bytes()).map_err(|e| format!("could not write the CLI session file: {e}"))
}

pub fn remove_session(paths: &Paths, port: u16) {
    let _ = std::fs::remove_file(session_file(paths, port));
}

fn read_session(dir: &std::path::Path, port: u16) -> Option<String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(session_path(dir, port)).ok()?).ok()?;
    (v["port"].as_u64() == Some(u64::from(port))).then(|| v["token"].as_str().map(str::to_string)).flatten().filter(|t| !t.is_empty())
}

/// The ports an instance may be on, in the order they are tried: `--port`, `BURITI_PORT`, the port saved in `port.txt`, the default.
pub fn candidate_ports(paths: &Paths, flag: Option<u16>) -> Vec<u16> {
    if let Some(p) = flag {
        return vec![p];
    }
    let mut v: Vec<u16> = Vec::new();
    let mut push = |p: u16| {
        if p >= 1024 && !v.contains(&p) {
            v.push(p);
        }
    };
    if let Some(p) = std::env::var("BURITI_PORT").ok().and_then(|s| s.trim().parse::<u16>().ok()) {
        push(p);
    }
    if let Some(p) = std::fs::read_to_string(paths.port_file()).ok().and_then(|s| s.trim().parse::<u16>().ok()) {
        push(p);
    }
    push(DEFAULT_WEB_PORT);
    v
}

#[derive(Clone)]
pub struct Client {
    pub port: u16,
    /// "127.0.0.1" for an instance on this computer; the address of another computer of the private network (`BURITI_REMOTE`)
    host: String,
    token: String,
    http: reqwest::Client,
}

/// `192.168.1.10:8421`, `192.168.1.10` (port 8421) or `http://192.168.1.10:8421/` -> (host, port). Only IPv4 literals: the
/// server refuses names (DNS rebinding), so a name could never work.
pub fn parse_remote(s: &str) -> Result<(String, u16), CliError> {
    let t = s.trim().trim_start_matches("http://").trim_end_matches('/');
    let (h, p) = match t.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|_| CliError::usage(format!("BURITI_REMOTE: \"{s}\" has an invalid port")))?),
        None => (t, crate::config::DEFAULT_WEB_PORT),
    };
    if h.parse::<std::net::Ipv4Addr>().is_err() {
        return Err(CliError::usage(format!("BURITI_REMOTE: \"{s}\" must be an IPv4 address like 192.168.1.10:8421 (the address shown by Buriti on the other computer)")));
    }
    Ok((h.to_string(), p))
}

pub struct ChatOutcome {
    pub text: String,
    pub usage: Option<Value>,
    /// the answer was stopped by Ctrl+C (`text` is what had arrived)
    pub cancelled: bool,
}

/// The message of an error body: the English text of a coded error, the `error.message` of an OpenAI-shaped one, or the text.
fn body_message(body: &str, status: reqwest::StatusCode) -> String {
    let t = body.trim();
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        if let Some(m) = v["error"]["message"].as_str().or_else(|| v["error"].as_str()) {
            return m.to_string();
        }
    }
    let e = crate::errcode::english(t);
    if e.trim().is_empty() {
        status.to_string()
    } else {
        e
    }
}

impl Client {
    pub fn new(port: u16, token: String) -> Self {
        // loopback only: a proxy from the environment must never see the session token
        // every request says it comes from the command line (a label for the run log; it grants nothing)
        let mut labels = reqwest::header::HeaderMap::new();
        labels.insert(reqwest::header::HeaderName::from_static(crate::runlog::CLIENT_HEADER), reqwest::header::HeaderValue::from_static("cli"));
        let http = reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(3)).default_headers(labels).build().expect("http client");
        Self { port, host: "127.0.0.1".into(), token, http }
    }

    /// An instance on another computer of the private network: the PIN shown by Buriti there is traded for a session token.
    pub async fn connect_remote(addr: &str, pin: &str) -> Result<Client, CliError> {
        let (host, port) = parse_remote(addr)?;
        let mut c = Client::new(port, String::new());
        c.host = host.clone();
        let r = c
            .http
            .post(c.url("/api/lan/pair"))
            .json(&serde_json::json!({ "pin": pin }))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| CliError::no_instance(format!("cannot reach {host}:{port}: {e}. Is Buriti running there with the network access switched on?")))?;
        match r.status().as_u16() {
            200 => {}
            401 => return Err(CliError::fail("wrong PIN (see the network window of Buriti on the other computer)")),
            403 => return Err(CliError::no_instance("network access is switched off on that computer (switch it on in Buriti: network button in the top bar)")),
            429 => return Err(CliError::fail("too many wrong PINs: wait 30 seconds")),
            503 => return Err(CliError::fail("too many devices are connected to that computer: disconnect one in its network window")),
            s => return Err(CliError::fail(format!("the other computer answered {s} to the pairing"))),
        }
        let v: Value = r.json().await.map_err(|e| CliError::fail(format!("unexpected pairing answer: {e}")))?;
        c.token = v["token"].as_str().ok_or_else(|| CliError::fail("the pairing answer has no token"))?.to_string();
        Ok(c)
    }

    /// The running instance, found through the session file of the candidate ports and confirmed with a request.
    pub async fn discover(paths: &Paths, port_flag: Option<u16>) -> Option<Client> {
        Self::discover_in(&session_dir(paths), candidate_ports(paths, port_flag)).await
    }

    /// Same, with the session folder and the ports given (tests use a folder of their own).
    pub async fn discover_in(dir: &std::path::Path, ports: Vec<u16>) -> Option<Client> {
        for p in ports {
            let Some(token) = read_session(dir, p) else { continue };
            let c = Client::new(p, token);
            if c.send(c.http.get(c.url("/api/engine/status")).timeout(Duration::from_secs(3))).await.is_ok() {
                return Some(c);
            }
        }
        None
    }

    pub fn url(&self, path: &str) -> String {
        format!("http://{}:{}{}", self.host, self.port, path)
    }

    async fn send(&self, rb: reqwest::RequestBuilder) -> Result<reqwest::Response, CliError> {
        let r = rb.header("X-Buriti-Token", &self.token).send().await.map_err(|e| {
            if e.is_connect() {
                CliError::no_instance(format!("cannot reach the instance on port {}: {e}", self.port))
            } else if e.is_timeout() {
                CliError::fail(format!("the instance on port {} did not answer in time", self.port))
            } else {
                CliError::fail(format!("request failed: {e}"))
            }
        })?;
        let s = r.status();
        if s.is_success() {
            return Ok(r);
        }
        let body = r.text().await.unwrap_or_default();
        let msg = body_message(&body, s);
        Err(match s.as_u16() {
            401 => CliError::no_instance(format!("the instance on port {} refused the session (is it a stale session file?)", self.port)),
            404 => CliError::not_found(msg),
            _ => CliError::fail(msg),
        })
    }

    async fn value(r: reqwest::Response) -> Result<Value, CliError> {
        r.json::<Value>().await.map_err(|e| CliError::fail(format!("the instance sent an answer that is not JSON: {e}")))
    }

    pub async fn get(&self, path: &str) -> Result<Value, CliError> {
        Self::value(self.send(self.http.get(self.url(path)).timeout(Duration::from_secs(120))).await?).await
    }

    pub async fn get_q(&self, path: &str, query: &[(&str, &str)]) -> Result<Value, CliError> {
        Self::value(self.send(self.http.get(self.url(path)).query(query).timeout(Duration::from_secs(120))).await?).await
    }

    /// The bytes of a download (an exported adapter).
    pub async fn get_bytes(&self, path: &str, query: &[(&str, &str)]) -> Result<Vec<u8>, CliError> {
        let r = self.send(self.http.get(self.url(path)).query(query).timeout(Duration::from_secs(600))).await?;
        r.bytes().await.map(|b| b.to_vec()).map_err(|e| CliError::fail(format!("the download failed: {e}")))
    }

    pub async fn post(&self, path: &str, body: &Value) -> Result<Value, CliError> {
        Self::value(self.send(self.http.post(self.url(path)).json(body).timeout(Duration::from_secs(600))).await?).await
    }

    pub async fn put(&self, path: &str, body: &Value) -> Result<Value, CliError> {
        Self::value(self.send(self.http.put(self.url(path)).json(body).timeout(Duration::from_secs(600))).await?).await
    }

    /// `POST /v1/audio/transcriptions` with the API key (the key goes in a header, never in a URL or an argument).
    pub async fn transcribe(&self, api_key: &str, content_type: &str, body: Vec<u8>) -> Result<String, CliError> {
        let rb = self
            .http
            .post(self.url("/v1/audio/transcriptions"))
            .header("Authorization", format!("Bearer {api_key}"))
            .header("Content-Type", content_type)
            .body(body)
            .timeout(Duration::from_secs(3600));
        // /v1 uses the API key, not the session token: send() adds the token header too, which /v1 ignores
        let r = self.send(rb).await?;
        r.text().await.map_err(|e| CliError::fail(format!("could not read the answer: {e}")))
    }

    /// `POST /api/chat`: streams the answer; `on_text` gets each piece as it arrives.
    pub async fn stream_chat(&self, body: &Value, on_text: impl FnMut(&str)) -> Result<ChatOutcome, CliError> {
        self.stream_chat_cancellable(body, on_text, || false).await
    }

    /// Same, and `cancel` is asked every 40 ms (also while the request has no answer yet): when it says true the request is dropped
    /// (the connection closes, so the instance stops generating) and what arrived so far is returned with `cancelled` set.
    pub async fn stream_chat_cancellable(&self, body: &Value, mut on_text: impl FnMut(&str), cancel: impl Fn() -> bool) -> Result<ChatOutcome, CliError> {
        let mut tick = tokio::time::interval(Duration::from_millis(40));
        let cancelled = |text: String, usage: Option<Value>| -> Result<ChatOutcome, CliError> { Ok(ChatOutcome { text, usage, cancelled: true }) };
        let send = self.send(self.http.post(self.url("/api/chat")).json(body));
        tokio::pin!(send);
        let r = loop {
            tokio::select! {
                biased;
                r = &mut send => break r?,
                _ = tick.tick() => {
                    if cancel() && !super::lineedit::planted(7) {
                        return cancelled(String::new(), None);
                    }
                }
            }
        };
        let mut stream = r.bytes_stream();
        let (mut buf, mut text, mut usage) = (String::new(), String::new(), None);
        let mut done = false;
        loop {
            let chunk = tokio::select! {
                biased;
                c = stream.next() => match c {
                    Some(c) => c,
                    None => break,
                },
                _ = tick.tick() => {
                    if cancel() && !super::lineedit::planted(7) {
                        return cancelled(text, usage);
                    }
                    continue;
                }
            };
            let chunk = chunk.map_err(|e| CliError::fail(format!("the answer was cut: {e}")))?;
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(p) = buf.find('\n') {
                let line: String = buf.drain(..=p).collect();
                if let Some(piece) = parse_sse_line(line.trim(), &mut usage, &mut done)? {
                    on_text(&piece);
                    text.push_str(&piece);
                }
            }
            if done {
                break;
            }
        }
        if !buf.trim().is_empty() && !done {
            if let Some(piece) = parse_sse_line(buf.trim(), &mut usage, &mut done)? {
                on_text(&piece);
                text.push_str(&piece);
            }
        }
        Ok(ChatOutcome { text, usage, cancelled: false })
    }
}

/// One line of the event stream: the text it carries, if any. `[DONE]` sets `done`; an error object is an error.
pub fn parse_sse_line(line: &str, usage: &mut Option<Value>, done: &mut bool) -> Result<Option<String>, CliError> {
    let Some(data) = line.strip_prefix("data:") else { return Ok(None) };
    let data = data.trim();
    if data == "[DONE]" {
        *done = true;
        return Ok(None);
    }
    let Ok(v) = serde_json::from_str::<Value>(data) else { return Ok(None) };
    if let Some(e) = v.get("error") {
        let m = e["message"].as_str().or_else(|| e.as_str()).unwrap_or("the engine reported an error");
        return Err(CliError::fail(crate::errcode::english(m)));
    }
    if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
        *usage = Some(u.clone());
    }
    let c = &v["choices"][0];
    let piece = c["delta"]["content"].as_str().or_else(|| c["text"].as_str()).unwrap_or("");
    Ok((!piece.is_empty()).then(|| piece.to_string()))
}
