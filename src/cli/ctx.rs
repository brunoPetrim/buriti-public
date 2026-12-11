//! What every command receives: where to print, how to reach the instance, where to read lines from, and the error type with the
//! exit code.

use std::{
    io::{IsTerminal, Write},
    sync::{Arc, Mutex},
};

use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use super::{
    boot,
    client::Client,
    lineedit::{quit_requested, reader_thread, Hist, Request},
    registry::Instance,
};
use crate::config::Paths;

pub const EXIT_OK: i32 = 0;
pub const EXIT_FAIL: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_NO_INSTANCE: i32 = 3;
pub const EXIT_NOT_FOUND: i32 = 4;
/// 128 + SIGINT: Ctrl+C twice at the prompt. A plain exit code, so it is the same on every system.
pub const EXIT_INTERRUPT: i32 = 130;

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
/// streamed. `None` = the input was closed. The thread reads a line only when asked (see `lineedit.rs`: it edits the line with the
/// arrow keys and keeps the history when the input is a terminal, and reads whole lines otherwise) and it prints the prompt itself.
pub struct LineReader {
    req: Option<std::sync::mpsc::Sender<Request>>,
    rx: UnboundedReceiver<Option<String>>,
}

impl LineReader {
    pub fn spawn_stdin(home: std::path::PathBuf, key_file: std::path::PathBuf, editor: bool) -> Self {
        let (tx, rx) = unbounded_channel();
        let (req, req_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || reader_thread(req_rx, tx, home, key_file, editor));
        Self { req: Some(req), rx }
    }

    /// Fixed lines (tests); the input "closes" after them.
    #[cfg(test)]
    pub fn from_lines(lines: &[&str]) -> Self {
        let (tx, rx) = unbounded_channel();
        for l in lines {
            let _ = tx.send(Some((*l).to_string()));
        }
        let _ = tx.send(None);
        Self { req: None, rx }
    }

    /// Does the reader print the prompt itself (the standard input) or must the caller (fixed lines)?
    pub fn prints_prompt(&self) -> bool {
        self.req.is_some()
    }

    pub async fn next(&mut self, prompt: &str, hist: Hist) -> Option<String> {
        if let Some(r) = &self.req {
            if r.send(Request { prompt: prompt.to_string(), hist }).is_err() {
                return None;
            }
        }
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
        let editor = self.tty && matches!(self.out, Out::Stdout);
        let (home, key_file) = (self.paths.home.clone(), self.paths.api_key_file());
        self.lines.get_or_insert_with(|| LineReader::spawn_stdin(home, key_file, editor))
    }

    /// Shows `prompt` and reads one line (`None` = the input was closed). `hist`: which history the Up key walks.
    pub async fn ask(&mut self, prompt: &str, hist: Hist) -> Option<String> {
        if quit_requested() {
            return None; // Ctrl+C twice: the program is already leaving
        }
        if !self.lines().prints_prompt() && !prompt.is_empty() {
            self.raw(prompt);
        }
        let line = self.lines().next(prompt, hist).await;
        if line.is_none() && quit_requested() {
            self.leave_on_interrupt().await;
        }
        line
    }

    /// Ctrl+C twice on an empty prompt (the terminal is already restored). The prompt of `buriti` stops its own server the way
    /// Ctrl+C always did (`main` then exits with 130); any other prompt stops what it started and exits with 130 here.
    async fn leave_on_interrupt(&mut self) {
        if let Some(e) = &self.embedded {
            e.shutdown.notify_one();
        } else {
            self.finish().await;
            std::process::exit(EXIT_INTERRUPT);
        }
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
        // another computer of the private network: BURITI_REMOTE=192.168.1.10:8421 and BURITI_PIN=123456 (shown by Buriti there)
        if let Ok(addr) = std::env::var("BURITI_REMOTE") {
            if !addr.trim().is_empty() {
                let pin = std::env::var("BURITI_PIN").map_err(|_| CliError::usage("BURITI_REMOTE is set: also set BURITI_PIN to the PIN shown by Buriti on that computer"))?;
                let c = Client::connect_remote(&addr, &pin).await?;
                self.client = Some(c.clone());
                return Ok(c);
            }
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
        let line = self.ask(&format!("{question} [y/N] "), Hist::Off).await.unwrap_or_default();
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
