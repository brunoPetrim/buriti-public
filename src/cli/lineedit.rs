//! The line editor of the interactive prompt (`buriti>` and the `>>>` of `chat`): Up/Down walk the history, Left/Right/Home/End/
//! Backspace/Delete edit the line. No crate: the keys are decoded here and the terminal mode comes from `termraw.rs`.
//!
//! Ctrl+C and Ctrl+D (D222; the raw mode turns the signal keys off, so the editor decides):
//! * Ctrl+C on a line with text drops the line (`^C`, a fresh prompt; it never reaches the history).
//! * Ctrl+C on an empty line prints the hint `(press Ctrl+C again, or Ctrl+D, to exit)` and a fresh prompt; a second Ctrl+C in a row
//!   (no other key between them) ends the program: `Outcome::Quit`, then the terminal is restored and the exit status is 130.
//! * Ctrl+D on an empty line closes the input (`Outcome::Eof`, status 0); on a line with text it deletes the character under the
//!   cursor, as in a shell (and does nothing at the end of the line).
//!
//! * `Decoder` / `KeyReader`: bytes (UTF-8 and the escape sequences of the arrow keys) to `Key`s. A paste that holds several lines
//!   gives several `Enter`s; keys typed ahead are kept for the next line.
//! * `Editor`: the buffer, the cursor and the history position (pure state, no output); `render` draws it.
//! * `run_edit`: one line, generic over the input and the output (the tests script it; the real terminal is `termraw`).
//! * The history file: `cli-history.txt` in the data folder, at most `MAX_ENTRIES` lines of `MAX_LEN` characters, written with the
//!   permissions of the other private files. It never holds the API key (a line that contains the key is not stored), the `key`
//!   command, a `config set` of anything that looks like a secret, a bearer token, or a line that starts with a space (the usual
//!   way to say "do not remember this"). Only the lines of the command prompt are stored; what is typed to the model in `chat`
//!   is kept in memory for the session only (the conversations of the app are encrypted on disk, so a plain-text file of them
//!   would be a step back). It is off with `buriti history --off`, or with `BURITI_CLI_HISTORY=off`.
//!
//! Not covered: lines wider than the terminal (the redraw repaints only the last row), and characters that take two columns (CJK)
//! are drawn as one when the cursor is moved.

use std::{
    collections::VecDeque,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub const MAX_ENTRIES: usize = 500;
pub const MAX_LEN: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Key {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    KillToStart,
    KillToEnd,
    KillWord,
    Interrupt,
    Eof,
    Other,
}

/// Bytes to keys. Keeps an unfinished sequence (an escape code or a UTF-8 character cut in the middle) for the next call.
#[derive(Default)]
pub struct Decoder {
    pend: Vec<u8>,
    last_cr: bool,
}

impl Decoder {
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Key> {
        self.pend.extend_from_slice(bytes);
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.pend.len() {
            let b = self.pend[i];
            let rest = &self.pend[i..];
            let (key, used): (Option<Key>, usize) = match b {
                0x1b => match rest.get(1) {
                    None => break, // a lone Esc: wait for the rest
                    Some(b'[') => {
                        // CSI: parameters, then a final byte 0x40..=0x7e
                        let end = match rest.iter().skip(2).position(|c| (0x40..=0x7e).contains(c)).map(|p| p + 2) {
                            Some(e) => e,
                            None if rest.len() > 32 => {
                                // never finished: not a key sequence, drop it
                                self.pend.clear();
                                return out;
                            }
                            None => break,
                        };
                        let params = std::str::from_utf8(&rest[2..end]).unwrap_or("");
                        let first = params.split(';').next().unwrap_or("");
                        let k = match rest[end] {
                            b'A' => Key::Up,
                            b'B' => Key::Down,
                            b'C' => Key::Right,
                            b'D' => Key::Left,
                            b'H' => Key::Home,
                            b'F' => Key::End,
                            b'~' => match first {
                                "1" | "7" => Key::Home,
                                "4" | "8" => Key::End,
                                "3" => Key::Delete,
                                _ => Key::Other,
                            },
                            _ => Key::Other,
                        };
                        // a modified arrow (Ctrl+Right is `ESC [ 1 ; 5 C`) is not an arrow of ours
                        let k = if params.contains(';') && rest[end] != b'~' { Key::Other } else { k };
                        (Some(k), end + 1)
                    }
                    Some(b'O') => match rest.get(2) {
                        None => break,
                        Some(c) => (
                            Some(match c {
                                b'A' => Key::Up,
                                b'B' => Key::Down,
                                b'C' => Key::Right,
                                b'D' => Key::Left,
                                b'H' => Key::Home,
                                b'F' => Key::End,
                                _ => Key::Other,
                            }),
                            3,
                        ),
                    },
                    Some(_) => (Some(Key::Other), 1), // Alt+key: only the Esc is dropped
                },
                b'\r' => (Some(Key::Enter), 1),
                b'\n' => (if self.last_cr { None } else { Some(Key::Enter) }, 1),
                0x7f | 0x08 => (Some(Key::Backspace), 1),
                0x03 => (Some(Key::Interrupt), 1),
                0x04 => (Some(Key::Eof), 1),
                0x01 => (Some(Key::Home), 1),
                0x05 => (Some(Key::End), 1),
                0x02 => (Some(Key::Left), 1),
                0x06 => (Some(Key::Right), 1),
                0x10 => (Some(Key::Up), 1),
                0x0e => (Some(Key::Down), 1),
                0x15 => (Some(Key::KillToStart), 1),
                0x0b => (Some(Key::KillToEnd), 1),
                0x17 => (Some(Key::KillWord), 1),
                0x00..=0x1f => (Some(Key::Other), 1),
                0x20..=0x7e => (Some(Key::Char(b as char)), 1),
                _ => {
                    let need = match b {
                        0xc2..=0xdf => 2,
                        0xe0..=0xef => 3,
                        0xf0..=0xf4 => 4,
                        _ => 0,
                    };
                    if need == 0 {
                        (Some(Key::Other), 1)
                    } else if rest.len() < need {
                        break;
                    } else {
                        match std::str::from_utf8(&rest[..need]).ok().and_then(|s| s.chars().next()) {
                            Some(c) => (Some(Key::Char(c)), need),
                            None => (Some(Key::Other), 1),
                        }
                    }
                }
            };
            self.last_cr = b == b'\r';
            i += used;
            if let Some(k) = key {
                out.push(k);
            }
        }
        self.pend.drain(..i);
        out
    }
}

/// Keys read from a byte stream (the standard input, or a script in the tests).
pub struct KeyReader<R: Read> {
    r: R,
    dec: Decoder,
    q: VecDeque<Key>,
}

impl<R: Read> KeyReader<R> {
    pub fn new(r: R) -> Self {
        Self { r, dec: Decoder::default(), q: VecDeque::new() }
    }

    /// The source of the bytes (to read whole lines when the line cannot be edited).
    pub fn inner(&mut self) -> &mut R {
        &mut self.r
    }

    /// The next key; `None` when the input is closed.
    pub fn next_key(&mut self) -> std::io::Result<Option<Key>> {
        let mut buf = [0u8; 64];
        loop {
            if let Some(k) = self.q.pop_front() {
                return Ok(Some(k));
            }
            match self.r.read(&mut buf) {
                Ok(0) => return Ok(None),
                Ok(n) => self.q.extend(self.dec.feed(&buf[..n])),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Act {
    Nothing,
    Redraw,
    Submit(String),
    Eof,
    Interrupt,
}

/// The line being edited and where the history is.
pub struct Editor {
    pub buf: Vec<char>,
    pub cur: usize,
    hist: Vec<String>,
    pos: usize,
    draft: Vec<char>,
}

impl Editor {
    pub fn new(hist: Vec<String>) -> Self {
        let pos = hist.len();
        Self { buf: Vec::new(), cur: 0, hist, pos, draft: Vec::new() }
    }

    pub fn text(&self) -> String {
        self.buf.iter().collect()
    }

    /// Drops the line being typed (Ctrl+C): the buffer, the history position and the saved draft go back to the start.
    fn discard(&mut self) {
        if planted(3) {
            return; // planted bug: the line is kept
        }
        self.buf.clear();
        self.cur = 0;
        self.pos = self.hist.len();
        self.draft.clear();
    }

    fn set(&mut self, s: &[char]) {
        self.buf = s.to_vec();
        self.cur = self.buf.len();
    }

    pub fn apply(&mut self, k: Key) -> Act {
        match k {
            Key::Char(c) if !c.is_control() => {
                self.buf.insert(self.cur, c);
                self.cur += 1;
                Act::Redraw
            }
            Key::Char(_) | Key::Other => Act::Nothing,
            Key::Enter => Act::Submit(self.text()),
            Key::Backspace => {
                if self.cur == 0 {
                    return Act::Nothing;
                }
                self.cur -= 1;
                self.buf.remove(self.cur);
                Act::Redraw
            }
            Key::Delete => self.delete_forward(),
            Key::Eof if self.buf.is_empty() => Act::Eof,
            Key::Eof => self.delete_forward(),
            Key::Left => {
                if self.cur == 0 {
                    return Act::Nothing;
                }
                self.cur -= 1;
                Act::Redraw
            }
            Key::Right => {
                if self.cur >= self.buf.len() {
                    return Act::Nothing;
                }
                self.cur += 1;
                Act::Redraw
            }
            Key::Home => {
                self.cur = 0;
                Act::Redraw
            }
            Key::End => {
                self.cur = self.buf.len();
                Act::Redraw
            }
            Key::KillToStart => {
                self.buf.drain(..self.cur);
                self.cur = 0;
                Act::Redraw
            }
            Key::KillToEnd => {
                self.buf.truncate(self.cur);
                Act::Redraw
            }
            Key::KillWord => {
                let mut s = self.cur;
                while s > 0 && self.buf[s - 1] == ' ' {
                    s -= 1;
                }
                while s > 0 && self.buf[s - 1] != ' ' {
                    s -= 1;
                }
                self.buf.drain(s..self.cur);
                self.cur = s;
                Act::Redraw
            }
            Key::Up => {
                if self.pos == 0 {
                    return Act::Nothing;
                }
                if self.pos == self.hist.len() && !planted(2) {
                    self.draft = self.buf.clone();
                }
                self.pos -= 1;
                let e: Vec<char> = self.hist[self.pos].chars().collect();
                self.set(&e);
                Act::Redraw
            }
            Key::Down => {
                if self.pos >= self.hist.len() {
                    return Act::Nothing;
                }
                self.pos += 1;
                let e: Vec<char> = if self.pos == self.hist.len() { self.draft.clone() } else { self.hist[self.pos].chars().collect() };
                self.set(&e);
                Act::Redraw
            }
            Key::Interrupt => Act::Interrupt,
        }
    }

    fn delete_forward(&mut self) -> Act {
        if self.cur >= self.buf.len() {
            return Act::Nothing;
        }
        self.buf.remove(self.cur);
        Act::Redraw
    }
}

/// The text that repaints the line: back to column 0, the prompt, the buffer, clear to the end, the cursor moved back to its place.
pub fn render(prompt: &str, buf: &[char], cur: usize) -> String {
    let line: String = buf.iter().collect();
    let back = buf.len().saturating_sub(cur);
    let mut s = format!("\r{prompt}{line}\x1b[K");
    if back > 0 {
        s.push_str(&format!("\x1b[{back}D"));
    }
    s
}

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Line(String),
    Eof,
    /// a second Ctrl+C in a row on an empty line: the program ends (status 130)
    Quit,
}

/// What is printed after `^C` when Ctrl+C is pressed on an empty line.
pub const EXIT_HINT: &str = "(press Ctrl+C again, or Ctrl+D, to exit)";

/// Reads one line with editing. Terminal output uses `\r\n` (the raw mode does not translate `\n`). Ctrl+C never returns a line: it
/// drops the text, or shows the hint, or (second one in a row on an empty line) returns `Quit`.
pub fn run_edit<R: Read, W: Write>(prompt: &str, hist: Vec<String>, keys: &mut KeyReader<R>, out: &mut W) -> std::io::Result<Outcome> {
    let mut ed = Editor::new(hist);
    write!(out, "{}", render(prompt, &ed.buf, ed.cur))?;
    out.flush()?;
    // Ctrl+C was just pressed on an empty line and nothing else since
    let mut armed = false;
    loop {
        let Some(k) = keys.next_key()? else {
            write!(out, "\r\n")?;
            out.flush()?;
            return Ok(Outcome::Eof);
        };
        if k != Key::Interrupt && !planted(4) {
            armed = false;
        }
        match ed.apply(k) {
            Act::Nothing => {}
            Act::Redraw => {
                write!(out, "{}", render(prompt, &ed.buf, ed.cur))?;
                out.flush()?;
            }
            Act::Submit(s) => {
                write!(out, "\r\n")?;
                out.flush()?;
                return Ok(Outcome::Line(s));
            }
            Act::Eof => {
                write!(out, "\r\n")?;
                out.flush()?;
                return Ok(Outcome::Eof);
            }
            Act::Interrupt => {
                write!(out, "^C\r\n")?;
                if !ed.buf.is_empty() {
                    ed.discard();
                    armed = false;
                } else if armed && !planted(5) {
                    out.flush()?;
                    return Ok(Outcome::Quit);
                } else {
                    if !planted(6) {
                        write!(out, "{EXIT_HINT}\r\n")?;
                    }
                    armed = true;
                }
                write!(out, "{}", render(prompt, &ed.buf, ed.cur))?;
                out.flush()?;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the history file

#[cfg(test)]
thread_local! {
    /// Test-only switch that turns one check off so a test can prove that it bites (CLAUDE.md rule 3). Per thread, so no other test sees it.
    pub static PLANTED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

pub(crate) fn planted(_n: u8) -> bool {
    #[cfg(test)]
    {
        PLANTED.with(|p| p.get() == _n)
    }
    #[cfg(not(test))]
    {
        false
    }
}

pub fn history_path(home: &Path) -> PathBuf {
    home.join("cli-history.txt")
}

fn off_marker(home: &Path) -> PathBuf {
    home.join("cli-history.off")
}

/// Is the history on? Off by the marker of `buriti history --off` or by `BURITI_CLI_HISTORY=off` (also `0`, `false`, `no`).
pub fn enabled(home: &Path) -> bool {
    if let Ok(v) = std::env::var("BURITI_CLI_HISTORY") {
        if matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
            return false;
        }
    }
    !off_marker(home).exists()
}

pub fn set_enabled(home: &Path, on: bool) -> std::io::Result<()> {
    if on {
        match std::fs::remove_file(off_marker(home)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    } else {
        crate::config::write_private(&off_marker(home), b"history is off\n")
    }
}

pub fn clear(home: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(history_path(home)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The stored lines, oldest first (at most `MAX_ENTRIES`, even if the file was edited by hand).
pub fn load(home: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(history_path(home)).unwrap_or_default();
    let all: Vec<String> = text.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect();
    let skip = all.len().saturating_sub(MAX_ENTRIES);
    all.into_iter().skip(skip).collect()
}

/// May this line be written to the history file?
pub fn storable(line: &str, secret: Option<&str>) -> bool {
    if line.trim().is_empty() || line.starts_with(' ') || line.chars().count() > MAX_LEN || line.contains(['\n', '\r']) {
        return false;
    }
    if !planted(1) {
        if let Some(s) = secret.filter(|s| s.len() >= 8) {
            if line.contains(s) {
                return false;
            }
        }
    }
    let lower = line.to_lowercase();
    let first = lower.split_whitespace().next().unwrap_or("");
    if first == "key" || lower.contains("bearer ") {
        return false;
    }
    if first == "config" && lower.split_whitespace().nth(1) == Some("set") && ["key", "token", "pass", "secret", "proxy", "@"].iter().any(|w| lower.contains(w)) {
        return false;
    }
    true
}

/// Adds `line` to the history file when the history is on and the line may be stored. Returns whether it was written.
pub fn remember(home: &Path, line: &str, secret: Option<&str>) -> bool {
    if !enabled(home) || !storable(line, secret) {
        return false;
    }
    let mut all = load(home);
    if all.last().map(String::as_str) == Some(line) {
        return false;
    }
    all.push(line.to_string());
    let skip = all.len().saturating_sub(MAX_ENTRIES);
    let mut body = all[skip..].join("\n");
    body.push('\n');
    crate::config::write_private(&history_path(home), body.as_bytes()).is_ok()
}

// ------------------------------------------------------------------------------------------------ the reading thread

/// Which history a prompt uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hist {
    /// the file (the command prompt)
    Disk,
    /// this run only (what is typed to the model)
    Session,
    /// none (a yes/no question)
    Off,
}

pub struct Request {
    pub prompt: String,
    pub hist: Hist,
}

/// Reads bytes up to the end of the line (the cooked way of reading when the line cannot be edited). `None` = the input is closed.
fn read_plain_line<R: Read>(r: &mut R) -> Option<String> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut one = [0u8; 1];
    loop {
        match r.read(&mut one) {
            Ok(0) => {
                if bytes.is_empty() {
                    return None;
                }
                break;
            }
            Ok(_) => {
                if one[0] == b'\n' {
                    break;
                }
                bytes.push(one[0]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return if bytes.is_empty() { None } else { Some(String::from_utf8_lossy(&bytes).trim_end_matches('\r').to_string()) },
        }
    }
    Some(String::from_utf8_lossy(&bytes).trim_end_matches('\r').to_string())
}

/// The thread that owns the standard input. It reads a line only when asked, so the terminal is in raw mode only while a line is
/// being edited (the answer of the model is printed in the normal mode). `editor`: try the raw mode; if it cannot be entered, or
/// `editor` is false, whole lines are read as before and the prompt is printed here.
pub fn reader_thread(req: std::sync::mpsc::Receiver<Request>, tx: tokio::sync::mpsc::UnboundedSender<Option<String>>, home: PathBuf, key_file: PathBuf, editor: bool) {
    reader_loop(req, tx, home, key_file, editor, std::io::stdin());
}

/// `reader_thread` over any byte source (the tests use a script).
pub fn reader_loop<R: Read>(req: std::sync::mpsc::Receiver<Request>, tx: tokio::sync::mpsc::UnboundedSender<Option<String>>, home: PathBuf, key_file: PathBuf, editor: bool, input: R) {
    let mut editing = editor;
    let mut session: Vec<String> = Vec::new();
    let mut keys = KeyReader::new(input);
    while let Ok(r) = req.recv() {
        let secret = std::fs::read_to_string(&key_file).ok().map(|s| s.trim().to_string());
        let hist = match r.hist {
            Hist::Disk if enabled(&home) => load(&home),
            Hist::Session => session.clone(),
            _ => Vec::new(),
        };
        let mut answer: Option<Outcome> = None;
        if editing {
            match super::termraw::RawGuard::enter() {
                Some(guard) => {
                    let mut out = std::io::stdout();
                    let res = run_edit(&r.prompt, hist, &mut keys, &mut out);
                    drop(guard);
                    answer = Some(res.unwrap_or(Outcome::Eof));
                }
                None => editing = false,
            }
        }
        let answer = answer.unwrap_or_else(|| {
            let mut o = std::io::stdout();
            let _ = write!(o, "{}", r.prompt);
            let _ = o.flush();
            match read_plain_line(keys.inner()) {
                Some(l) => Outcome::Line(l),
                None => Outcome::Eof,
            }
        });
        match settle(answer, r.hist, &home, secret.as_deref(), &mut session) {
            Step::Reply(reply) => {
                if tx.send(reply).is_err() {
                    break;
                }
            }
            Step::Quit => {
                // the terminal is already back in its normal mode (the guard was dropped): `Ctx::ask` ends the program
                QUIT.store(true, std::sync::atomic::Ordering::SeqCst);
                let _ = tx.send(None);
                break;
            }
        }
    }
}

/// What the reading thread does with the outcome of one prompt.
#[derive(Debug, PartialEq, Eq)]
pub enum Step {
    /// send this to the caller (`None` = the input is closed)
    Reply(Option<String>),
    /// the user pressed Ctrl+C twice on an empty line
    Quit,
}

/// Stores the line in the history where the rules allow it and decides what is sent back.
pub fn settle(answer: Outcome, hist: Hist, home: &Path, secret: Option<&str>, session: &mut Vec<String>) -> Step {
    match answer {
        Outcome::Line(l) => {
            match hist {
                Hist::Disk => {
                    remember(home, &l, secret);
                }
                Hist::Session if !l.trim().is_empty() && session.last() != Some(&l) => session.push(l.clone()),
                _ => {}
            }
            Step::Reply(Some(l))
        }
        Outcome::Eof => Step::Reply(None),
        Outcome::Quit => Step::Quit,
    }
}

/// Set by the reading thread when Ctrl+C was pressed twice in a row on an empty line.
static QUIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Did the user ask to leave with Ctrl+C Ctrl+C? (The exit status is then 130.)
pub fn quit_requested() -> bool {
    QUIT.load(std::sync::atomic::Ordering::SeqCst)
}
