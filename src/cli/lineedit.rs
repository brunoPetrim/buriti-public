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
//! * The history file: `cli-history.bin` in the data folder, at most `MAX_ENTRIES` lines of `MAX_LEN` characters, encrypted with the key of the
//!   conversations and written with the permissions of the other private files (when the key cannot be read nothing is stored). A plain-text
//!   `cli-history.txt` of an earlier version is read into it once and deleted. It never holds the API key (a line that contains the key is not stored), the `key`
//!   command, a `config set` of anything that looks like a secret, a bearer token, or a line that starts with a space (the usual
//!   way to say "do not remember this"). Only the lines of the command prompt are stored; what is typed to the model in `chat`
//!   is kept in memory for the session only. It is off with `buriti history --off`, or with `BURITI_CLI_HISTORY=off`.
//!
//! A19 (item 12 of 0.8.6), all in this file and its helpers:
//! * Word moves: Ctrl+Left / Ctrl+Right (`ESC [ 1 ; 5 D` / `ESC [ 1 ; 5 C`, also `ESC [ 5 D` / `ESC [ 5 C` and `ESC O d` / `ESC O c` of rxvt),
//!   Alt+Left / Alt+Right (`ESC [ 1 ; 3 D` / `ESC [ 1 ; 3 C`) and Alt+B / Alt+F (`ESC b` / `ESC f`, what macOS terminals send for Option+arrows).
//!   A word is a run of letters, digits and `_`. Ctrl+Backspace on the Windows console (the byte 8; Backspace is the byte 127 there) and
//!   Alt+Backspace (`ESC DEL`) delete the previous word. Ctrl+W is unchanged (up to the previous space).
//! * Tab completion (`complete.rs`): one match completes (with a space), several complete the common beginning, a second Tab lists them.
//! * Ctrl+R: reverse search in the history of the prompt (`(reverse-i-search)\`text': line`). Characters narrow the search, Ctrl+R again
//!   goes to the next older match, Enter runs the found line, Esc or Ctrl+G cancels (the line you were typing comes back), any other key
//!   leaves the search and edits the found line. Esc alone is read as a key only while the search is open (a lone ESC byte is otherwise
//!   waited for, because an escape code can arrive in two pieces).
//! * Lines wider than the terminal (`linewidth.rs`): the width comes from the terminal (`termraw::width`: ioctl on Unix, the console
//!   buffer on Windows; unknown = no wrapping, as before); the repaint goes back up over the wrapped rows; CJK characters count as 2 columns.
//!
//! Not covered: Alt+D, Ctrl+Y (yank), bracketed paste, right-to-left text, and what a given terminal really sends for each key was only
//! read from the documentation of the terminals, not captured (see DECISIONS).

use std::{
    collections::VecDeque,
    io::{Read, Write},
    path::{Path, PathBuf},
};

use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};

use super::{
    complete::{complete, CompleteCtx, Kind},
    linewidth::{columns_text, Painter},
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
    /// Ctrl+Left, Alt+Left, Alt+B
    WordLeft,
    /// Ctrl+Right, Alt+Right, Alt+F
    WordRight,
    /// Ctrl+Backspace (Windows console), Alt+Backspace: delete the previous word
    KillWordBack,
    Tab,
    /// Ctrl+R
    ReverseSearch,
    /// Ctrl+G
    Cancel,
    /// a lone Esc (only read while a reverse search is open)
    Esc,
    Interrupt,
    Eof,
    Other,
}

/// Bytes to keys. Keeps an unfinished sequence (an escape code or a UTF-8 character cut in the middle) for the next call.
#[derive(Default)]
pub struct Decoder {
    pend: Vec<u8>,
    last_cr: bool,
    /// a lone ESC at the end of what was read is the Esc key (set while a reverse search is open) instead of the start of a code
    pub lone_esc: bool,
    /// the byte 8 is Ctrl+Backspace (the Windows console sends 127 for Backspace); elsewhere it is Backspace
    pub ctrl_backspace: bool,
}

/// The key for a modifier of an arrow: `1;5` Ctrl, `1;3` Alt (a word move); Shift and the rest are not ours.
fn modified_arrow(params: &str, fin: u8) -> Key {
    let word = |left: bool| {
        let swap = planted_a19(14);
        if left != swap {
            Key::WordLeft
        } else {
            Key::WordRight
        }
    };
    let left = fin == b'D';
    let mut it = params.split(';');
    let first = it.next().unwrap_or("");
    match it.next() {
        Some("5") | Some("3") | Some("7") if first == "1" => word(left),
        None if first == "5" => word(left),
        _ => Key::Other,
    }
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
                    None if self.lone_esc => (Some(Key::Esc), 1),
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
                            b'C' | b'D' if !params.is_empty() => modified_arrow(params, rest[end]),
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
                        // a modified Up, Down, Home or End (`ESC [ 1 ; 5 A`) is not a key of ours; Ctrl/Alt + Left/Right are word moves (above)
                        let k = if params.contains(';') && rest[end] != b'~' && !matches!(k, Key::WordLeft | Key::WordRight) { Key::Other } else { k };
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
                                b'c' => Key::WordRight, // rxvt: Ctrl+Right
                                b'd' => Key::WordLeft,
                                _ => Key::Other,
                            }),
                            3,
                        ),
                    },
                    Some(b'b') => (Some(Key::WordLeft), 2),
                    Some(b'f') => (Some(Key::WordRight), 2),
                    Some(0x7f) => (Some(Key::KillWordBack), 2),
                    Some(_) => (Some(Key::Other), 1), // another Alt+key: only the Esc is dropped
                },
                b'\r' => (Some(Key::Enter), 1),
                b'\n' => (if self.last_cr { None } else { Some(Key::Enter) }, 1),
                0x08 if self.ctrl_backspace => (Some(Key::KillWordBack), 1),
                0x7f | 0x08 => (Some(Key::Backspace), 1),
                0x09 => (Some(Key::Tab), 1),
                0x12 => (Some(Key::ReverseSearch), 1),
                0x07 => (Some(Key::Cancel), 1),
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

    /// The decoder (the editor switches `lone_esc` on while a reverse search is open; the Windows reader sets `ctrl_backspace`).
    pub fn decoder_mut(&mut self) -> &mut Decoder {
        &mut self.dec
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
    /// a second Tab: show these candidates
    List(Vec<String>),
    Eof,
    Interrupt,
}

/// A run of letters, digits and `_` is a word.
fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Where Ctrl+Left goes: the start of the word before the cursor (separators before it are skipped).
pub fn word_left(buf: &[char], cur: usize) -> usize {
    let mut i = cur.min(buf.len());
    if !planted_a19(1) {
        while i > 0 && !is_word(buf[i - 1]) {
            i -= 1;
        }
    }
    while i > 0 && is_word(buf[i - 1]) {
        i -= 1;
    }
    i
}

/// Where Ctrl+Right goes: the end of the next word (separators before it are skipped).
pub fn word_right(buf: &[char], cur: usize) -> usize {
    let mut i = cur.min(buf.len());
    while i < buf.len() && !is_word(buf[i]) {
        i += 1;
    }
    if planted_a19(2) {
        return buf.len();
    }
    while i < buf.len() && is_word(buf[i]) {
        i += 1;
    }
    i
}

/// The reverse search that is open (Ctrl+R).
struct Search {
    query: Vec<char>,
    /// the history entry that is shown
    idx: Option<usize>,
    saved: Vec<char>,
    saved_cur: usize,
    failed: bool,
}

/// The newest entry at or before `from` that contains `q`.
fn find_back(hist: &[String], q: &[char], from: Option<usize>) -> Option<usize> {
    let q: String = q.iter().collect();
    let mut i = from?;
    if i >= hist.len() {
        return None;
    }
    loop {
        if hist[i].contains(&q) {
            return Some(i);
        }
        if i == 0 {
            return None;
        }
        i -= 1;
    }
}

/// The line being edited and where the history is.
pub struct Editor {
    pub buf: Vec<char>,
    pub cur: usize,
    hist: Vec<String>,
    pos: usize,
    draft: Vec<char>,
    search: Option<Search>,
    /// the last Tab had several candidates (the next one, if nothing more can be completed, lists them)
    tab_armed: bool,
}

impl Editor {
    pub fn new(hist: Vec<String>) -> Self {
        let pos = hist.len();
        Self { buf: Vec::new(), cur: 0, hist, pos, draft: Vec::new(), search: None, tab_armed: false }
    }

    pub fn searching(&self) -> bool {
        self.search.is_some()
    }

    /// The prompt of an open reverse search (it replaces the normal prompt).
    pub fn search_prompt(&self) -> Option<String> {
        self.search.as_ref().map(|s| format!("({}reverse-i-search)`{}': ", if s.failed { "failed " } else { "" }, s.query.iter().collect::<String>()))
    }

    fn show_match(&mut self, i: usize) {
        let e: Vec<char> = self.hist[i].chars().collect();
        self.set(&e);
        if let Some(s) = self.search.as_mut() {
            s.idx = Some(i);
            s.failed = false;
        }
    }

    fn search_key(&mut self, k: Key) -> Act {
        let last = self.hist.len().checked_sub(1);
        match k {
            Key::Char(c) if !c.is_control() => {
                let Some(s) = self.search.as_mut() else { return Act::Nothing };
                s.query.push(c);
                let from = s.idx.or(last);
                let q = s.query.clone();
                match find_back(&self.hist, &q, from) {
                    Some(i) => self.show_match(i),
                    None => {
                        if let Some(s) = self.search.as_mut() {
                            s.failed = true;
                        }
                    }
                }
                Act::Redraw
            }
            Key::Esc => self.cancel_search(),
            Key::Char(_) | Key::Other | Key::Tab => Act::Nothing,
            Key::Backspace => {
                let Some(s) = self.search.as_mut() else { return Act::Nothing };
                s.query.pop();
                s.idx = None;
                s.failed = false;
                let q = s.query.clone();
                if q.is_empty() {
                    self.buf.clear();
                    self.cur = 0;
                } else if let Some(i) = find_back(&self.hist, &q, last) {
                    self.show_match(i);
                } else if let Some(s) = self.search.as_mut() {
                    s.failed = true;
                }
                Act::Redraw
            }
            Key::ReverseSearch => {
                let Some(s) = self.search.as_mut() else { return Act::Nothing };
                if s.query.is_empty() {
                    return Act::Nothing;
                }
                let from = match s.idx {
                    Some(i) if planted_a19(6) => Some(i),
                    Some(i) => i.checked_sub(1),
                    None => last,
                };
                let q = s.query.clone();
                match find_back(&self.hist, &q, from) {
                    Some(i) => self.show_match(i),
                    None => {
                        if let Some(s) = self.search.as_mut() {
                            s.failed = true;
                        }
                    }
                }
                Act::Redraw
            }
            Key::Enter => {
                if self.search.as_ref().is_some_and(|s| s.idx.is_some()) {
                    self.search = None;
                    self.pos = self.hist.len();
                    Act::Submit(self.text())
                } else {
                    self.cancel_search()
                }
            }
            Key::Cancel => self.cancel_search(),
            Key::Interrupt => self.cancel_search(),
            // any other key leaves the search with the found line in the buffer and does its normal job
            other => {
                self.search = None;
                self.apply(other)
            }
        }
    }

    fn cancel_search(&mut self) -> Act {
        if let Some(s) = self.search.take() {
            if !planted_a19(7) {
                self.buf = s.saved;
                self.cur = s.saved_cur;
            }
        }
        Act::Redraw
    }

    /// Tab: completes the word before the cursor (`complete.rs`).
    pub fn apply_tab(&mut self, cc: &CompleteCtx) -> Act {
        if self.search.is_some() {
            return Act::Nothing;
        }
        let comp = complete(&self.buf, self.cur, cc);
        let word_len = comp.end - comp.start;
        match comp.candidates.len() {
            0 => {
                self.tab_armed = false;
                Act::Nothing
            }
            1 => {
                self.tab_armed = false;
                let mut text: Vec<char> = comp.candidates[0].chars().collect();
                if !planted_a19(3) && self.buf.get(comp.end) != Some(&' ') {
                    text.push(' ');
                }
                self.buf.splice(comp.start..comp.end, text.iter().copied());
                self.cur = comp.start + text.len();
                Act::Redraw
            }
            _ => {
                let common: Vec<char> = comp.common.chars().collect();
                if common.len() > word_len {
                    self.buf.splice(comp.start..comp.end, common.iter().copied());
                    self.cur = comp.start + common.len();
                    self.tab_armed = true;
                    Act::Redraw
                } else if self.tab_armed || planted_a19(11) {
                    Act::List(comp.candidates)
                } else {
                    self.tab_armed = true;
                    Act::Nothing
                }
            }
        }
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
        if k != Key::Tab {
            self.tab_armed = false;
        }
        if self.search.is_some() {
            return self.search_key(k);
        }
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
            Key::WordLeft => {
                let n = word_left(&self.buf, self.cur);
                if n == self.cur {
                    return Act::Nothing;
                }
                self.cur = n;
                Act::Redraw
            }
            Key::WordRight => {
                let n = word_right(&self.buf, self.cur);
                if n == self.cur {
                    return Act::Nothing;
                }
                self.cur = n;
                Act::Redraw
            }
            Key::KillWordBack => {
                let s = word_left(&self.buf, self.cur);
                if s == self.cur {
                    return Act::Nothing;
                }
                self.buf.drain(s..self.cur);
                self.cur = s;
                Act::Redraw
            }
            Key::ReverseSearch => {
                self.search = Some(Search { query: Vec::new(), idx: None, saved: self.buf.clone(), saved_cur: self.cur, failed: false });
                Act::Redraw
            }
            Key::Tab | Key::Cancel | Key::Esc => Act::Nothing,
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

/// What the editor needs to know about the terminal and the prompt: the width (read at every repaint, so a resized window is
/// followed), the kind of prompt for Tab, and the installed model names (read only when Tab needs them).
pub struct EditEnv {
    pub width: Box<dyn Fn() -> Option<usize>>,
    pub kind: Kind,
    pub models: Box<dyn Fn() -> Vec<String>>,
}

impl EditEnv {
    /// No wrapping, no completion (what the tests that do not care use).
    pub fn plain() -> Self {
        EditEnv { width: Box::new(|| None), kind: Kind::None, models: Box::new(Vec::new) }
    }
}

fn repaint<W: Write>(out: &mut W, p: &mut Painter, ed: &Editor, prompt: &str, env: &EditEnv) -> std::io::Result<()> {
    let sp = ed.search_prompt();
    let pr = sp.as_deref().unwrap_or(prompt);
    write!(out, "{}", p.paint(pr, &ed.buf, ed.cur, (env.width)()))?;
    out.flush()
}

/// Reads one line with editing. Terminal output uses `\r\n` (the raw mode does not translate `\n`). Ctrl+C never returns a line: it
/// drops the text, or shows the hint, or (second one in a row on an empty line) returns `Quit`.
pub fn run_edit<R: Read, W: Write>(prompt: &str, hist: Vec<String>, keys: &mut KeyReader<R>, out: &mut W) -> std::io::Result<Outcome> {
    run_edit_env(prompt, hist, keys, out, &EditEnv::plain())
}

/// `run_edit` with the terminal width and the completion context.
pub fn run_edit_env<R: Read, W: Write>(prompt: &str, hist: Vec<String>, keys: &mut KeyReader<R>, out: &mut W, env: &EditEnv) -> std::io::Result<Outcome> {
    let mut ed = Editor::new(hist);
    let mut painter = Painter::new();
    repaint(out, &mut painter, &ed, prompt, env)?;
    // the last paint showed the reverse-search prompt
    let mut shown_search = false;
    // Ctrl+C was just pressed on an empty line and nothing else since
    let mut armed = false;
    loop {
        keys.decoder_mut().lone_esc = ed.searching();
        let Some(k) = keys.next_key()? else {
            write!(out, "{}\r\n", painter.to_end())?;
            out.flush()?;
            return Ok(Outcome::Eof);
        };
        if k != Key::Interrupt && !planted(4) {
            armed = false;
        }
        let act = if k == Key::Tab {
            let models = if env.kind == Kind::Command { (env.models)() } else { Vec::new() };
            ed.apply_tab(&CompleteCtx { kind: env.kind, models: &models })
        } else {
            ed.apply(k)
        };
        match act {
            Act::Nothing => {}
            Act::Redraw => {
                repaint(out, &mut painter, &ed, prompt, env)?;
                shown_search = ed.searching();
            }
            Act::List(items) => {
                write!(out, "{}\r\n{}\r\n", painter.to_end(), columns_text(&items, (env.width)()))?;
                painter.reset();
                repaint(out, &mut painter, &ed, prompt, env)?;
            }
            Act::Submit(s) => {
                if shown_search {
                    repaint(out, &mut painter, &ed, prompt, env)?;
                }
                write!(out, "{}\r\n", painter.to_end())?;
                out.flush()?;
                return Ok(Outcome::Line(s));
            }
            Act::Eof => {
                write!(out, "{}\r\n", painter.to_end())?;
                out.flush()?;
                return Ok(Outcome::Eof);
            }
            Act::Interrupt => {
                write!(out, "{}^C\r\n", painter.to_end())?;
                painter.reset();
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
                repaint(out, &mut painter, &ed, prompt, env)?;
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

/// The planted bugs of the A19 round (`BURITI_PLANT_A19_CLI=<n>`, read from the environment of the test process; nothing in a release build).
pub(crate) fn planted_a19(_n: u32) -> bool {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A19_CLI").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(_n)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The installed model names for Tab (a read of the models folder; nothing from the network).
pub fn installed_models(home: &Path) -> Vec<String> {
    crate::v1_swap::installed_ids(&paths_of(home))
}

pub fn history_path(home: &Path) -> PathBuf {
    home.join("cli-history.bin")
}

/// The plain-text file of earlier versions.
pub(super) fn legacy_path(home: &Path) -> PathBuf {
    home.join("cli-history.txt")
}

const SEAL_MAGIC: &[u8; 4] = b"BRL1";
const SEAL_AAD: &[u8] = b"cli-history";

/// The cipher of the conversations. The tests keep their key beside the test folder, never in the profile of the person who runs them.
fn cipher(home: &Path) -> Option<ChaCha20Poly1305> {
    let paths = paths_of(home);
    let key = if cfg!(test) { home.join("cli-test-key.bin") } else { paths.key_file() };
    crate::history::HistoryStore::open(paths.history, &key).ok().map(|s| s.cipher())
}

/// Writes the lines, encrypted. `false` when there is no key or the disk refuses.
fn store(home: &Path, lines: &[String]) -> bool {
    let body = lines.join("\n");
    if crate::hardening::plant_a63(9) {
        return crate::config::write_private(&history_path(home), body.as_bytes()).is_ok(); // planted: plain text on the disk
    }
    let Some(c) = cipher(home) else { return false };
    let mut nonce = [0u8; 12];
    if getrandom::fill(&mut nonce).is_err() {
        return false;
    }
    let Ok(ct) = c.encrypt(Nonce::from_slice(&nonce), Payload { msg: body.as_bytes(), aad: SEAL_AAD }) else { return false };
    let mut out = Vec::with_capacity(16 + ct.len());
    out.extend_from_slice(SEAL_MAGIC);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ct);
    crate::config::write_private(&history_path(home), &out).is_ok()
}

fn read_sealed(home: &Path) -> Option<String> {
    let data = std::fs::read(history_path(home)).ok()?;
    if data.len() < 32 || &data[..4] != SEAL_MAGIC {
        return None;
    }
    let plain = cipher(home)?.decrypt(Nonce::from_slice(&data[4..16]), Payload { msg: &data[16..], aad: SEAL_AAD }).ok()?;
    String::from_utf8(plain).ok()
}

/// The last `MAX_ENTRIES` lines that are not blank.
fn newest(text: &str) -> Vec<String> {
    let all: Vec<String> = text.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect();
    let skip = all.len().saturating_sub(MAX_ENTRIES);
    all.into_iter().skip(skip).collect()
}

fn paths_of(home: &Path) -> crate::config::Paths {
    crate::config::Paths { home: home.to_path_buf(), models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json") }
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
    for f in [history_path(home), legacy_path(home)] {
        match std::fs::remove_file(f) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

/// The stored lines, oldest first (at most `MAX_ENTRIES`, even if the file was edited by hand).
pub fn load(home: &Path) -> Vec<String> {
    let mut text = read_sealed(home).unwrap_or_default();
    let old = legacy_path(home);
    let Ok(plain) = std::fs::read(&old) else { return newest(&text) };
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&plain));
    let all = newest(&text);
    if store(home, &all) && !crate::hardening::plant_a63(10) {
        let _ = std::fs::remove_file(&old); // the plain-text file goes only when its lines are safe in the encrypted one
    }
    all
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
    store(home, &all[skip..])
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
    // on the Windows console the byte 8 is Ctrl+Backspace (Backspace is 127); the tests keep the old reading of it
    keys.decoder_mut().ctrl_backspace = cfg!(windows) && !cfg!(test);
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
                    let kind = match r.hist {
                        Hist::Disk => Kind::Command,
                        Hist::Session => Kind::Chat,
                        Hist::Off => Kind::None,
                    };
                    let models_home = home.clone();
                    let env = EditEnv { width: Box::new(super::termraw::width), kind, models: Box::new(move || installed_models(&models_home)) };
                    let res = run_edit_env(&r.prompt, hist, &mut keys, &mut out, &env);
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
