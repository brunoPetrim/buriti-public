//! What every command receives: where to print, how to reach the instance, where to read lines from, and the error type with the
//! exit code.

use std::{
    io::{IsTerminal, Write},
    sync::{Arc, Mutex},
};

use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use super::{boot, client::Client, registry::Instance};
use crate::config::Paths;

pub const EXIT_OK: i32 = 0;
pub const EXIT_FAIL: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_NO_INSTANCE: i32 = 3;
pub const EXIT_NOT_FOUND: i32 = 4;

#[derive(Debug, Clone)]
pub struct CliError {
    pub code: i32,
    pub msg: String,
}

impl CliError {
    pub fn new(code: i32, msg: impl Into<String>) -> Self {
        Self { code, msg: msg.into() }
    }
    pub fn fail(msg: impl Into<String>) -> Self {
        Self::new(EXIT_FAIL, msg)
    }
    pub fn usage(msg: impl Into<String>) -> Self {
        Self::new(EXIT_USAGE, msg)
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(EXIT_NOT_FOUND, msg)
    }
    pub fn no_instance(msg: impl Into<String>) -> Self {
        Self::new(EXIT_NO_INSTANCE, msg)
    }
    /// The JSON the error is printed as with `--json`.
    pub fn to_json(&self) -> Value {
        json!({ "error": self.msg, "code": self.code })
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

pub type CliResult = Result<(), CliError>;

/// Where the output goes: the terminal, or a buffer (tests).
#[derive(Clone)]
pub enum Out {
    Stdout,
    Buf(Arc<Mutex<String>>),
}

/// Lines typed by the user, read on a thread of their own so that waiting for input never blocks the server or an answer being
/// streamed. `None` = the input was closed.
pub struct LineReader {
    rx: UnboundedReceiver<Option<String>>,
}

impl LineReader {
    pub fn spawn_stdin() -> Self {
        let (tx, rx) = unbounded_channel();
        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            loop {
                let mut line = String::new();
                match stdin.read_line(&mut line) {
                    Ok(0) | Err(_) => {
                        let _ = tx.send(None);
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Some(line.trim_end_matches(['\r', '\n']).to_string())).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Self { rx }
    }

    /// Fixed lines (tests); the input "closes" after them.
    #[cfg(test)]
    pub fn from_lines(lines: &[&str]) -> Self {
        let (tx, rx) = unbounded_channel();
        for l in lines {
            let _ = tx.send(Some((*l).to_string()));
        }
        let _ = tx.send(None);
        Self { rx }
    }

    pub async fn next(&mut self) -> Option<String> {
        self.rx.recv().await.flatten()
    }
}

/// Facts about the instance this process started itself in `buriti` (so the embedded prompt needs no session file).
#[derive(Clone)]
pub struct Embedded {
    pub port: u16,
    pub token: String,
    pub shutdown: Arc<tokio::sync::Notify>,
}

pub struct Ctx {
    pub paths: Paths,
    pub json: bool,
    /// the `--port` of the command being run
    pub port: Option<u16>,
    pub out: Out,
    /// stdin is a terminal (a person is typing)
    pub tty: bool,
    pub embedded: Option<Embedded>,
    /// true inside the prompt (the prompt-only commands and the in-chat limits depend on it)
    pub in_prompt: bool,
    client: Option<Client>,
    headless: Option<boot::Headless>,
    lines: Option<LineReader>,
}

impl Ctx {
    pub fn new(paths: Paths) -> Self {
        Self { paths, json: false, port: None, out: Out::Stdout, tty: std::io::stdin().is_terminal(), embedded: None, in_prompt: false, client: None, headless: None, lines: None }
    }

    /// A context that talks to an instance on `port` (the test server) and prints into a buffer (tests).
    #[cfg(test)]
    pub fn for_test(paths: Paths, port: u16, token: &str) -> (Self, Arc<Mutex<String>>) {
        let buf = Arc::new(Mutex::new(String::new()));
        let mut c = Self::new(paths);
        c.out = Out::Buf(buf.clone());
        c.tty = false;
        c.embedded = Some(Embedded { port, token: token.to_string(), shutdown: Arc::new(tokio::sync::Notify::new()) });
        (c, buf)
    }

    pub fn set_lines(&mut self, l: LineReader) {
        self.lines = Some(l);
    }

    pub fn lines(&mut self) -> &mut LineReader {
        self.lines.get_or_insert_with(LineReader::spawn_stdin)
    }

    pub fn say(&self, s: &str) {
        match &self.out {
            Out::Stdout => {
                let mut o = std::io::stdout().lock();
                let _ = writeln!(o, "{s}");
            }
            Out::Buf(b) => {
                let mut g = b.lock().unwrap_or_else(|e| e.into_inner());
                g.push_str(s);
                g.push('\n');
            }
        }
    }

    /// Text without a final newline (streamed answers).
    pub fn raw(&self, s: &str) {
        write_raw(&self.out, s);
    }

    /// One JSON value on its own line.
    pub fn say_json(&self, v: &Value) {
        self.say(&v.to_string());
    }

    /// Progress or notes that are not the result: stderr, so a pipe of the result stays clean.
    pub fn note(&self, s: &str) {
        if matches!(self.out, Out::Stdout) {
            eprintln!("{s}");
        }
    }

    /// The instance for a command of kind `need`: the one this process runs (embedded), the running one found through the
    /// session file, or (`Boot`) a headless one started here and stopped when the command is over.
    pub async fn client(&mut self, need: Instance) -> Result<Client, CliError> {
        if let Some(c) = &self.client {
            return Ok(c.clone());
        }
        if let Some(e) = &self.embedded {
            let c = Client::new(e.port, e.token.clone());
            self.client = Some(c.clone());
            return Ok(c);
        }
        if let Some(c) = Client::discover(&self.paths, self.port).await {
            self.client = Some(c.clone());
            return Ok(c);
        }
        if need == Instance::Boot {
            self.note("No Buriti instance is running: starting one without the web screen for this command...");
            let (c, h) = boot::start_headless(&self.paths).await.map_err(CliError::fail)?;
            self.headless = Some(h);
            self.client = Some(c.clone());
            return Ok(c);
        }
        Err(CliError::no_instance("no Buriti instance is running (start one with `buriti`, or use a command that can start its own)"))
    }

    /// Forgets the connection of a command (the prompt calls it between commands: the instance may have restarted).
    pub fn forget_client(&mut self) {
        if self.headless.is_none() && self.embedded.is_none() {
            self.client = None;
        }
    }

    /// Stops the headless instance, if this context started one.
    pub async fn finish(&mut self) {
        if let Some(h) = self.headless.take() {
            boot::stop_headless(h).await;
        }
        self.client = None;
    }

    /// Asks a yes/no question; `yes` skips it. Without a terminal and without `yes` the answer is "not asked" (usage error).
    pub async fn confirm(&mut self, question: &str, yes: bool) -> Result<bool, CliError> {
        if yes {
            return Ok(true);
        }
        if !self.tty && !matches!(self.out, Out::Buf(_)) {
            return Err(CliError::usage("this needs confirmation and there is no terminal: pass --yes"));
        }
        self.raw(&format!("{question} [y/N] "));
        let line = self.lines().next().await.unwrap_or_default();
        Ok(matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes"))
    }
}

/// Writes text without a newline to `out` and flushes (a streamed answer). A free function so a streaming closure can own a clone of
/// `Out` instead of borrowing the whole context.
pub fn write_raw(out: &Out, s: &str) {
    match out {
        Out::Stdout => {
            let mut o = std::io::stdout().lock();
            let _ = write!(o, "{s}");
            let _ = o.flush();
        }
        Out::Buf(b) => b.lock().unwrap_or_else(|e| e.into_inner()).push_str(s),
    }
}
