//! Embeddings through the package llama-server, for the models the own engine cannot read (D142): BERT-style encoders
//! (BGE-M3) and `gemma-embedding` (EmbeddingGemma). A second llama-server, started only for this (127.0.0.1, an
//! OS-chosen port, `--embedding`; the pooling comes from the GGUF), kept while a job or an idle window needs it and then
//! ended. It never touches the chat engine, which may run another model at the same time.
//!
//! Only the binary the user installed through the app (or `BURITI_ENGINE`) is ever started, like the chat engine.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use tokio::process::{Child, Command};

/// Architectures that only llama.cpp runs and that are embedding encoders.
const LLAMA_ARCHS: [&str; 7] = ["bert", "nomic-bert", "nomic-bert-moe", "modern-bert", "jina-bert-v2", "gemma-embedding", "neo-bert"];

/// Which engine serves an embedding file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    /// the own engine, in process (decoder-only embedders: Qwen3-Embedding...)
    Own,
    /// the package llama-server
    Llama,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Own => "own",
            Backend::Llama => "llama",
        }
    }
}

/// The backend of a GGUF read only from its metadata; `None` = not an embedder this program can run.
pub fn backend(path: &Path) -> Option<Backend> {
    if crate::embeddings::check_embedder_file(path).is_ok() {
        return Some(Backend::Own);
    }
    let g = crate::native::gguf::Gguf::open(path).ok()?;
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str())?;
    LLAMA_ARCHS.contains(&arch).then_some(Backend::Llama)
}

/// Tokens per input the server accepts: passages are about 300 tokens, a text of digits or a rare script may need a few times that.
const CONTEXT: usize = 2048;
const START_TIMEOUT: Duration = Duration::from_secs(240);
/// A resident server is ended after this long without use.
const IDLE: Duration = Duration::from_secs(90);

pub struct Server {
    child: Option<Child>,
    port: u16,
    http: reqwest::Client,
    /// the `--api-key` the child was started with (NET-02: none of these children is open to anyone who finds the port)
    key: Option<String>,
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).timeout(Duration::from_secs(10 * 60)).build().expect("http client")
}

fn os_port() -> Result<u16, String> {
    std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).map_err(|e| format!("no free local port: {e}"))
}

/// What a server started here is for: vectors (`--embedding`) or a score per (question, passage) pair (`--reranking`, D152).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Embedding,
    Reranking,
}

/// The flags of the embedding server; a separate function so a test can read them.
pub fn args(model: &Path, port: u16, threads: usize) -> Vec<OsString> {
    args_for(Kind::Embedding, model, port, threads)
}

pub fn args_for(kind: Kind, model: &Path, port: u16, threads: usize) -> Vec<OsString> {
    let (ctx, threads) = (CONTEXT.to_string(), threads.to_string());
    let flag = if kind == Kind::Reranking { "--reranking" } else { "--embedding" };
    let mut a: Vec<OsString> = vec!["--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string().into(), "-m".into(), model.into(), flag.into()];
    for (k, v) in [("-c", &ctx), ("-b", &ctx), ("-ub", &ctx), ("-np", &"1".to_string()), ("-ngl", &"0".to_string()), ("-t", &threads)] {
        a.push(k.into());
        a.push(v.into());
    }
    a
}

impl Server {
    /// A server that is already running (tests).
    pub fn connect(port: u16) -> Server {
        Server { child: None, port, http: client(), key: None }
    }

    /// Same, for a server that wants the key (tests).
    pub fn connect_with_key(port: u16, key: &str) -> Server {
        Server { child: None, port, http: client(), key: Some(key.to_string()) }
    }

    /// Adds the key to a request to this child (the one place for the header of this module).
    fn authed(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.key {
            Some(k) => crate::engine::child_auth::authed(rb, k),
            None => rb,
        }
    }

    pub async fn spawn_kind(kind: Kind, bin: &Path, model: &Path, log: &Path) -> Result<Server, String> {
        if !bin.is_file() {
            return Err(crate::errcode::coded("err_engine_missing", &[&bin.display().to_string()], format!("Engine not found: {}", bin.display())));
        }
        let port = os_port()?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
        let log_file = std::fs::File::create(log).map_err(|e| format!("{}: {e}", log.display()))?;
        let log_err = log_file.try_clone().map_err(|e| e.to_string())?;
        let bin_owned = bin.to_path_buf();
        tokio::task::spawn_blocking(move || crate::engine::integrity::verify_for_launch(&bin_owned)).await.map_err(|e| e.to_string())??; // SUP-02
        let key = crate::engine::child_auth::new_secret()?;
        let mut cmd = Command::new(bin);
        cmd.args(args_for(kind, model, port, threads));
        cmd.args(crate::engine::child_auth::key_args(&key));
        if let Some(dir) = bin.parent().filter(|d| !d.as_os_str().is_empty()) {
            cmd.current_dir(dir); // the libraries sit next to the binary
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::from(log_file)).stderr(Stdio::from(log_err)).kill_on_drop(true);
        crate::hardening::scrub_secrets_tokio(&mut cmd);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        crate::child_guard::before_spawn(&mut cmd);
        let child = cmd.spawn().map_err(|e| crate::errcode::coded("err_engine_start", &[&e.to_string()], format!("Failed to start the engine: {e}")))?;
        crate::child_guard::after_spawn(&child);
        let mut s = Server { child: Some(child), port, http: client(), key: Some(key) };
        s.wait_ready(START_TIMEOUT).await?;
        Ok(s)
    }

    async fn wait_ready(&mut self, limit: Duration) -> Result<(), String> {
        let t0 = Instant::now();
        let url = format!("http://127.0.0.1:{}/health", self.port);
        loop {
            if let Some(c) = self.child.as_mut() {
                if let Ok(Some(code)) = c.try_wait() {
                    return Err(format!("the embedding engine exited ({code}) while loading the model"));
                }
            }
            if matches!(self.authed(self.http.get(&url).timeout(Duration::from_secs(2))).send().await, Ok(r) if r.status().is_success()) {
                return Ok(());
            }
            if t0.elapsed() > limit {
                self.kill();
                return Err(format!("the embedding engine did not become ready in {} s", limit.as_secs()));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// One vector per input, in order, L2-normalized (whatever the server did).
    pub async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let r = self
            .authed(self.http.post(format!("http://127.0.0.1:{}/v1/embeddings", self.port)))
            .json(&json!({ "input": inputs, "model": "buriti-embed", "encoding_format": "float" }))
            .send()
            .await
            .map_err(|e| format!("the embedding engine did not answer: {e}"))?;
        let status = r.status();
        let body: Value = r.json().await.map_err(|e| format!("the embedding engine answered something unreadable: {e}"))?;
        if !status.is_success() {
            let m = body.pointer("/error/message").and_then(Value::as_str).unwrap_or("error");
            return Err(format!("the embedding engine refused the request ({status}): {m}"));
        }
        parse_vectors(&body, inputs.len())
    }

    /// One relevance score per document, in order (D152). The server answers `results[{index, relevance_score}]`.
    pub async fn rerank(&self, query: &str, docs: &[String]) -> Result<(Vec<f32>, usize), String> {
        let r = self
            .authed(self.http.post(format!("http://127.0.0.1:{}/rerank", self.port)))
            .json(&json!({ "model": "buriti-rerank", "query": query, "documents": docs }))
            .send()
            .await
            .map_err(|e| format!("the reranking engine did not answer: {e}"))?;
        let status = r.status();
        let body: Value = r.json().await.map_err(|e| format!("the reranking engine answered something unreadable: {e}"))?;
        if !status.is_success() {
            let m = body.pointer("/error/message").and_then(Value::as_str).unwrap_or("error");
            return Err(format!("the reranking engine refused the request ({status}): {m}"));
        }
        let tokens = body.pointer("/usage/total_tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
        Ok((parse_scores(&body, docs.len())?, tokens))
    }

    /// Ends the process now (a no-op for a server that was not started here).
    pub fn kill(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.start_kill();
        }
        self.child = None;
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.kill();
    }
}

/// `data[i].embedding` ordered by `index`; the count, one size for all and finite numbers are checked.
pub fn parse_vectors(body: &Value, want: usize) -> Result<Vec<Vec<f32>>, String> {
    let data = body.get("data").and_then(Value::as_array).ok_or("the embedding engine answered without `data`")?;
    if data.len() != want {
        return Err(format!("the embedding engine returned {} vectors for {want} texts", data.len()));
    }
    let mut rows: Vec<(usize, Vec<f32>)> = Vec::with_capacity(want);
    for (pos, d) in data.iter().enumerate() {
        let at = d.get("index").and_then(Value::as_u64).map_or(pos, |i| i as usize);
        let v: Vec<f32> = d.get("embedding").and_then(Value::as_array).ok_or("a vector is missing")?.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect();
        if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
            return Err("the embedding engine returned an empty or invalid vector".into());
        }
        rows.push((at, v));
    }
    rows.sort_by_key(|r| r.0);
    if rows.iter().enumerate().any(|(i, r)| r.0 != i) || rows.iter().any(|r| r.1.len() != rows[0].1.len()) {
        return Err("the embedding engine returned vectors out of order or of different sizes".into());
    }
    let mut out: Vec<Vec<f32>> = rows.into_iter().map(|r| r.1).collect();
    for v in &mut out {
        crate::embeddings::l2_normalize(v)?;
    }
    Ok(out)
}

/// `results[i].relevance_score` by `index`: the count, every index once and finite numbers are checked.
pub fn parse_scores(body: &Value, want: usize) -> Result<Vec<f32>, String> {
    let res = body.get("results").and_then(Value::as_array).ok_or("the reranking engine answered without `results`")?;
    if res.len() != want {
        return Err(format!("the reranking engine returned {} scores for {want} documents", res.len()));
    }
    let mut out = vec![f32::NAN; want];
    for (pos, d) in res.iter().enumerate() {
        let at = d.get("index").and_then(Value::as_u64).map_or(pos, |i| i as usize);
        let s = d.get("relevance_score").and_then(Value::as_f64).ok_or("a score is missing")?;
        if at >= want || !out[at].is_nan() || !s.is_finite() {
            return Err("the reranking engine returned an invalid or repeated score".into());
        }
        out[at] = s as f32;
    }
    Ok(out)
}

// ------------------------------------------------------------------ the resident server

struct Resident {
    model: PathBuf,
    server: Arc<Server>,
    last_used: Instant,
}

/// One embedding request at a time (the CPU is all used by one) and one server alive.
static RESIDENT: tokio::sync::Mutex<Option<Resident>> = tokio::sync::Mutex::const_new(None);
/// The reranking server (D152) has its own slot: a search that embeds a question and then reranks its passages must not
/// restart a server at each step. Still never more than one of each.
static RESIDENT_RERANK: tokio::sync::Mutex<Option<Resident>> = tokio::sync::Mutex::const_new(None);

fn slot(kind: Kind) -> &'static tokio::sync::Mutex<Option<Resident>> {
    match kind {
        Kind::Embedding => &RESIDENT,
        Kind::Reranking => &RESIDENT_RERANK,
    }
}

/// Embeds with the server of `model`, starting it if needed. `keep` leaves it running (ended after `IDLE` without use);
/// otherwise it is ended after this call. A failure ends it too, so the next call starts a clean one.
pub async fn run(bin: &Path, model: &Path, log: &Path, inputs: &[String], keep: bool) -> Result<Vec<Vec<f32>>, String> {
    let mut g = RESIDENT.lock().await;
    ensure(&mut g, Kind::Embedding, bin, model, log).await?;
    let r = g.as_mut().expect("just set");
    r.last_used = Instant::now();
    let out = r.server.embed(inputs).await;
    if !keep || out.is_err() {
        *g = None;
    }
    out
}

/// Starts the server of `kind` for `model` unless it is the one already running.
async fn ensure(g: &mut Option<Resident>, kind: Kind, bin: &Path, model: &Path, log: &Path) -> Result<(), String> {
    if g.as_ref().is_none_or(|r| r.model != model) {
        *g = None; // never two servers of a kind
        let server = Arc::new(Server::spawn_kind(kind, bin, model, log).await?);
        *g = Some(Resident { model: model.to_path_buf(), server, last_used: Instant::now() });
        tokio::spawn(reap_when_idle(kind, model.to_path_buf()));
    }
    Ok(())
}

/// Scores the documents with the reranking server of `model` (D152); `keep` as in [`run`].
pub async fn run_rerank(bin: &Path, model: &Path, log: &Path, query: &str, docs: &[String], keep: bool) -> Result<(Vec<f32>, usize), String> {
    let mut g = RESIDENT_RERANK.lock().await;
    ensure(&mut g, Kind::Reranking, bin, model, log).await?;
    let r = g.as_mut().expect("just set");
    r.last_used = Instant::now();
    let out = r.server.rerank(query, docs).await;
    if !keep || out.is_err() {
        *g = None;
    }
    out
}

async fn reap_when_idle(kind: Kind, model: PathBuf) {
    loop {
        tokio::time::sleep(IDLE).await;
        let mut g = slot(kind).lock().await;
        match g.as_ref() {
            Some(r) if r.model == model => {
                if r.last_used.elapsed() >= IDLE {
                    *g = None;
                    eprintln!("[search] embedding engine ended (idle)");
                    return;
                }
            }
            _ => return,
        }
    }
}

/// Ends the server now (from a blocking thread: the end of an indexing job).
pub fn release_blocking() {
    *RESIDENT.blocking_lock() = None;
}

/// Ends the reranking server now.
#[allow(dead_code)]
pub fn release_rerank_blocking() {
    *RESIDENT_RERANK.blocking_lock() = None;
}
