//! The transport trait and the stdio transport: one JSON-RPC message per line over the standard streams of a program (specification 2026-07-28,
//! basic/transports/stdio). The same type runs over any pair of streams, which is how the tests speak to a server inside the test process.

use std::{
    collections::{HashMap, VecDeque},
    future::Future,
    path::Path,
    process::Stdio,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    process::{Child, Command},
    sync::oneshot,
    task::JoinHandle,
    time::Instant,
};

use super::{clean, plant};
use crate::{child_guard, errcode::coded};

/// The longest line (message) of a program. A longer one ends the connection.
#[cfg(not(test))]
pub const MAX_LINE: usize = 4 * 1024 * 1024;
#[cfg(test)]
pub const MAX_LINE: usize = 64 * 1024;
/// How much of the error output of a program is kept (the end of it).
pub const MAX_TAIL: usize = 8 * 1024;
const WRITE_LIMIT: Duration = Duration::from_secs(10);
/// How long a program may take to leave after its input is closed.
const LEAVE: Duration = Duration::from_secs(2);
/// A server that keeps asking us for things is cut off after this many.
const MAX_ASKS: u32 = 1000;

/// Why a request has no answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Fail {
    Timeout,
    Stopped,
    /// the program ended or the connection was closed
    Closed,
    TooBig,
    /// 401 or 403
    Auth(u16),
    /// a redirect to another address
    Redirect,
    /// a server of the older protocol forgot our session
    Session,
    Http(u16),
    /// the server said something that is not an answer
    Reply(&'static str),
    /// the server could not be reached (a short English reason without the address)
    Net(String),
}

/// What a transport needs to know about a message besides its text.
#[derive(Clone, Debug, Default)]
pub struct Meta {
    pub method: String,
    /// the name of the tool in a `tools/call`
    pub name: Option<String>,
    /// protocol version for the header (none before the version is agreed)
    pub version: Option<String>,
    /// 2026-07-28 and later: every request carries its own metadata
    pub modern: bool,
    /// extra headers (`Mcp-Param-*`)
    pub params: Vec<(String, String)>,
    /// may this request be cancelled with a notification? (never `initialize`)
    pub cancellable: bool,
}

#[async_trait]
pub trait Transport: Send + Sync {
    /// Sends one request and gives back the whole answer message (`result` or `error`).
    async fn request(&self, id: u64, msg: Value, meta: &Meta, limit: Duration, stop: &AtomicBool) -> Result<Value, Fail>;
    async fn notify(&self, msg: Value, meta: &Meta) -> Result<(), Fail>;
    async fn close(&self);
    fn is_open(&self) -> bool;
    /// Did the server say that its list of tools changed (since the last time this was asked)?
    fn take_changed(&self) -> bool;
    /// The end of the error output of the program (cleaned).
    fn tail(&self) -> String;
    fn is_http(&self) -> bool;
}

/// Waits for `fut` with a time limit, looking at `stop` twenty times a second.
pub async fn wait<F: Future>(fut: F, limit: Duration, stop: &AtomicBool) -> Result<F::Output, Fail> {
    tokio::pin!(fut);
    let end = Instant::now() + limit;
    loop {
        if stop.load(Ordering::SeqCst) {
            return Err(Fail::Stopped);
        }
        let tick = end.min(Instant::now() + Duration::from_millis(50));
        tokio::select! {
            biased;
            r = &mut fut => return Ok(r),
            _ = tokio::time::sleep_until(tick) => {
                if Instant::now() >= end {
                    return Err(Fail::Timeout);
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ messages from the server

pub enum Incoming {
    Reply(u64),
    /// a request of the server and the answer it gets
    Ask(Value),
    ToolsChanged,
    Nothing,
}

/// A server never makes us do anything: `ping` is answered, every other request (sampling, elicitation, roots) gets the protocol error "method not found".
pub fn incoming(m: &Value) -> Incoming {
    if let Some(method) = m.get("method").and_then(Value::as_str) {
        return match m.get("id") {
            Some(id @ (Value::String(_) | Value::Number(_))) => Incoming::Ask(if method == "ping" || plant(13) {
                json!({ "jsonrpc": "2.0", "id": id, "result": {} })
            } else {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "Method not found: this client offers no sampling, elicitation or roots" } })
            }),
            _ if method == "notifications/tools/list_changed" => Incoming::ToolsChanged,
            _ => Incoming::Nothing,
        };
    }
    match m.get("id").and_then(Value::as_u64) {
        Some(id) if m.get("result").is_some() || m.get("error").is_some() => Incoming::Reply(id),
        _ => Incoming::Nothing,
    }
}

/// One message, or the messages of a batch (an array, protocol 2025-03-26).
pub fn messages(v: Value) -> Vec<Value> {
    match v {
        Value::Array(a) => a,
        other => vec![other],
    }
}

pub fn cancelled(id: u64) -> Value {
    json!({ "jsonrpc": "2.0", "method": "notifications/cancelled", "params": { "requestId": id, "reason": "stopped by the user or by the time limit" } })
}

// ------------------------------------------------------------------------------------------------ lines over two streams

type Writer = Arc<tokio::sync::Mutex<Option<Box<dyn AsyncWrite + Send + Unpin>>>>;

struct State {
    pending: Mutex<HashMap<u64, oneshot::Sender<Value>>>,
    open: AtomicBool,
    too_big: AtomicBool,
    changed: AtomicBool,
    tail: Mutex<VecDeque<u8>>,
}

impl State {
    fn shut(&self) {
        self.open.store(false, Ordering::SeqCst);
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).clear(); // the waiting requests see their sender go away
    }
}

/// The program and everything it started.
struct Proc {
    child: Child,
    tree: child_guard::Tree,
}

pub struct LineTransport {
    w: Writer,
    st: Arc<State>,
    proc: tokio::sync::Mutex<Option<Proc>>,
    tasks: Vec<JoinHandle<()>>,
}

impl Drop for LineTransport {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
        // the program itself ends with `kill_on_drop`, the programs it started with `Tree`
    }
}

/// One line without its end, at most `max` bytes. `Ok(None)` = the end of the stream, `Err(true)` = too long, `Err(false)` = the stream failed.
async fn read_line<R: AsyncBufRead + Unpin>(r: &mut R, max: usize) -> Result<Option<Vec<u8>>, bool> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        let (used, done) = {
            let buf = r.fill_buf().await.map_err(|_| false)?;
            if buf.is_empty() {
                return Ok(if out.is_empty() { None } else { Some(out) });
            }
            match buf.iter().position(|b| *b == b'\n') {
                Some(i) => {
                    out.extend_from_slice(&buf[..i]);
                    (i + 1, true)
                }
                None => {
                    out.extend_from_slice(buf);
                    (buf.len(), false)
                }
            }
        };
        r.consume(used);
        if out.len() > max && !plant(14) {
            return Err(true);
        }
        if done {
            return Ok(Some(out));
        }
    }
}

async fn write_message(w: &Writer, st: &State, msg: &Value) -> Result<(), Fail> {
    let mut line = msg.to_string(); // compact JSON has no line break
    line.push('\n');
    let r = tokio::time::timeout(WRITE_LIMIT, async {
        let mut g = w.lock().await;
        let out = g.as_mut().ok_or(Fail::Closed)?;
        out.write_all(line.as_bytes()).await.map_err(|_| Fail::Closed)?;
        out.flush().await.map_err(|_| Fail::Closed)
    })
    .await;
    match r {
        Ok(Ok(())) => Ok(()),
        // a message cut in the middle would spoil the next one: the connection ends
        _ => {
            st.shut();
            Err(Fail::Closed)
        }
    }
}

async fn read_loop(r: Box<dyn AsyncRead + Send + Unpin>, w: Writer, st: Arc<State>) {
    let mut r = BufReader::new(r);
    let asks = AtomicU32::new(0);
    loop {
        let line = match read_line(&mut r, MAX_LINE).await {
            Ok(Some(l)) => l,
            Ok(None) | Err(false) => break,
            Err(true) => {
                st.too_big.store(true, Ordering::SeqCst);
                break;
            }
        };
        // a line that is not JSON is ignored: some programs print a greeting on the wrong stream
        let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
        for m in messages(v) {
            match incoming(&m) {
                Incoming::Reply(id) => {
                    let tx = st.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                    if let Some(tx) = tx {
                        let _ = tx.send(m);
                    }
                }
                Incoming::Ask(answer) => {
                    if asks.fetch_add(1, Ordering::SeqCst) >= MAX_ASKS || write_message(&w, &st, &answer).await.is_err() {
                        st.shut();
                        return;
                    }
                }
                Incoming::ToolsChanged => st.changed.store(true, Ordering::SeqCst),
                Incoming::Nothing => {}
            }
        }
    }
    st.shut();
}

async fn tail_loop(mut r: Box<dyn AsyncRead + Send + Unpin>, st: Arc<State>) {
    let mut buf = [0u8; 4096];
    while let Ok(n) = r.read(&mut buf).await {
        if n == 0 {
            break;
        }
        let mut t = st.tail.lock().unwrap_or_else(|e| e.into_inner());
        t.extend(&buf[..n]);
        let over = t.len().saturating_sub(MAX_TAIL);
        if !plant(15) {
            t.drain(..over);
        }
    }
}

impl LineTransport {
    /// Speaks over `r` (what the server writes) and `w` (what we write). `err` is its error output, if there is one.
    pub fn over(r: Box<dyn AsyncRead + Send + Unpin>, w: Box<dyn AsyncWrite + Send + Unpin>, err: Option<Box<dyn AsyncRead + Send + Unpin>>) -> Self {
        let st = Arc::new(State {
            pending: Mutex::new(HashMap::new()),
            open: AtomicBool::new(true),
            too_big: AtomicBool::new(false),
            changed: AtomicBool::new(false),
            tail: Mutex::new(VecDeque::new()),
        });
        let w: Writer = Arc::new(tokio::sync::Mutex::new(Some(w)));
        let mut tasks = vec![tokio::spawn(read_loop(r, w.clone(), st.clone()))];
        if let Some(e) = err {
            tasks.push(tokio::spawn(tail_loop(e, st.clone())));
        }
        LineTransport { w, st, proc: tokio::sync::Mutex::new(None), tasks }
    }
}

/// Takes the request out of the list when its waiter goes away for any reason.
struct Unlist<'a>(&'a State, u64);

impl Drop for Unlist<'_> {
    fn drop(&mut self) {
        self.0.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.1);
    }
}

#[async_trait]
impl Transport for LineTransport {
    async fn request(&self, id: u64, msg: Value, meta: &Meta, limit: Duration, stop: &AtomicBool) -> Result<Value, Fail> {
        let gone = || if self.st.too_big.load(Ordering::SeqCst) { Fail::TooBig } else { Fail::Closed };
        let (tx, rx) = oneshot::channel();
        self.st.pending.lock().unwrap_or_else(|e| e.into_inner()).insert(id, tx);
        let _unlist = Unlist(&self.st, id);
        if !self.is_open() {
            return Err(gone());
        }
        write_message(&self.w, &self.st, &msg).await.map_err(|_| gone())?;
        match wait(rx, limit, stop).await {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(_)) => Err(gone()),
            Err(f) => {
                if meta.cancellable && !plant(16) {
                    let _ = write_message(&self.w, &self.st, &cancelled(id)).await;
                }
                Err(f)
            }
        }
    }

    async fn notify(&self, msg: Value, _meta: &Meta) -> Result<(), Fail> {
        write_message(&self.w, &self.st, &msg).await
    }

    /// Closes the input of the program, gives it a moment to leave, then ends it and everything it started.
    async fn close(&self) {
        self.st.shut();
        if let Ok(mut g) = tokio::time::timeout(Duration::from_millis(500), self.w.lock()).await {
            *g = None;
        }
        if let Some(mut p) = self.proc.lock().await.take() {
            let left = tokio::time::timeout(LEAVE, p.child.wait()).await.is_ok();
            if plant(17) {
                std::mem::forget(p); // planted: what is still running stays
                return;
            }
            p.tree.kill();
            if !left {
                let _ = p.child.kill().await;
            }
        }
    }

    fn is_open(&self) -> bool {
        self.st.open.load(Ordering::SeqCst)
    }

    fn take_changed(&self) -> bool {
        self.st.changed.swap(false, Ordering::SeqCst)
    }

    fn tail(&self) -> String {
        let bytes: Vec<u8> = self.st.tail.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect();
        clean::text(&String::from_utf8_lossy(&bytes), usize::MAX).0
    }

    fn is_http(&self) -> bool {
        false
    }
}

// ------------------------------------------------------------------------------------------------ starting a program

/// The variables a third-party program gets from our environment: what a program needs to start and to find its own files, nothing else (no token, no
/// proxy with a password, none of our own switches).
pub fn keep_for_program(name: &str) -> bool {
    const KEEP: [&str; 33] = [
        "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "HOMEDRIVE", "HOMEPATH", "USERPROFILE", "USERNAME", "USER", "LOGNAME", "APPDATA",
        "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "OS", "LANG", "LANGUAGE",
        "TZ", "TERM", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME",
    ];
    let u = name.to_ascii_uppercase();
    KEEP.contains(&u.as_str()) || u.starts_with("LC_")
}

/// Starts the program, with no shell. The caller has checked the consent. `cwd`: an empty folder of our own, so that nothing is picked up from the folder
/// Buriti was started in.
pub fn spawn(program: &str, args: &[String], env: &std::collections::BTreeMap<String, String>, cwd: &Path) -> Result<LineTransport, String> {
    let failed = |e: std::io::Error| {
        let d = crate::server::io_kind_text(&e);
        coded("err_mcp_spawn", &[&d], format!("The program could not be started: {d}"))
    };
    crate::fsafe::ensure_private_dir(cwd).map_err(failed)?;
    let mut cmd = Command::new(program);
    cmd.args(args).current_dir(cwd).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    if !plant(18) {
        cmd.env_clear();
        for (k, v) in std::env::vars_os() {
            if k.to_str().is_some_and(keep_for_program) {
                cmd.env(k, v);
            }
        }
    }
    cmd.envs(env);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    child_guard::Tree::prepare(&mut cmd);
    child_guard::before_spawn(&mut cmd);
    let mut child = cmd.spawn().map_err(failed)?;
    child_guard::after_spawn(&child);
    let tree = child_guard::Tree::of(&child);
    let (Some(i), Some(o), Some(e)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
        return Err(coded("err_mcp_spawn", &["pipes"], "The program could not be started: pipes"));
    };
    let mut t = LineTransport::over(Box::new(o), Box::new(i), Some(Box::new(e)));
    *t.proc.get_mut() = Some(Proc { child, tree });
    Ok(t)
}
