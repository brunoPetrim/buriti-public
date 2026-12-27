//! "Report this problem" (D143): redaction, the prefilled GitHub issue link, and the crash record of the server.
//!
//! Buriti sends nothing by itself. The page captures its errors, this module (the ONE implementation, tested in Rust) turns the raw
//! events into the text of an issue with everything private removed, and builds a link to the public issue form
//! (`.github/ISSUE_TEMPLATE/problem.yml`) that the user opens in their own browser, under their own account, after reading and
//! editing every word. Routes: `POST /api/report/prepare`, `POST /api/report/link`, `GET /api/report/last-crash`,
//! `POST /api/report/dismiss`.
//!
//! What never goes in: chat text, prompts, attachments, search queries (the page never captures request or response bodies, URL
//! queries are cut here, quoted text of messages is replaced), the session token, the API key, absolute paths, e-mails, user and
//! host names, IP addresses. `redact` is the last line of defence and runs on every string that leaves this module.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use axum::{extract::State, http::StatusCode, routing::get, routing::post, Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::errcode::coded;
use crate::server::Shared;

pub const ISSUES_URL: &str = "https://github.com/brunoPetrim/buriti-public/issues";
pub const NEW_ISSUE_URL: &str = "https://github.com/brunoPetrim/buriti-public/issues/new";
pub const TEMPLATE: &str = "problem.yml";
/// Field ids of `.github/ISSUE_TEMPLATE/problem.yml` that this module fills (a test compares them with the file).
pub const FIELD_IDS: [&str; 9] = ["what", "steps", "system", "ram", "version", "engine", "processor", "model", "log"];
/// Hard limit of the whole address (browsers and GitHub accept about 8 KB).
pub const URL_LIMIT: usize = 7000;
const MSG_MAX: usize = 300;
const STACK_FRAMES: usize = 14;
const FRAME_MAX: usize = 160;
const MAX_EVENTS: usize = 20;
const INPUT_MAX: usize = 20_000;
const PASTE_NOTE: &str = "The text is too long for a link: it was copied to the clipboard. Paste it here (Ctrl+V).";

// ---------------------------------------------------------------------------------------------- redaction

/// What is private on this machine and the running session; every string is cleaned against it.
#[derive(Default, Clone, Debug)]
pub struct Private {
    /// session token, API key, anything that must never appear (exact match)
    pub secrets: Vec<String>,
    /// home folder, data folder (replaced before the generic path rules)
    pub dirs: Vec<String>,
    /// user name, host name (matched as whole words, case-insensitive)
    pub names: Vec<String>,
}

impl Private {
    /// The private values of this machine, read from the environment (nothing is sent anywhere).
    pub fn from_env(secrets: Vec<String>, dirs: Vec<String>) -> Self {
        let mut p = Private { secrets, dirs, names: vec![] };
        for k in ["USERPROFILE", "HOME"] {
            if let Some(v) = std::env::var_os(k) {
                p.dirs.push(v.to_string_lossy().into_owned());
            }
        }
        for k in ["USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "HOSTNAME", "USERDOMAIN"] {
            if let Some(v) = std::env::var_os(k) {
                p.names.push(v.to_string_lossy().into_owned());
            }
        }
        p
    }
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn replace_exact(s: &str, needle: &str, with: &str, ci: bool) -> String {
    if needle.is_empty() {
        return s.to_string();
    }
    if !ci {
        return s.replace(needle, with);
    }
    let hay: Vec<char> = s.chars().collect();
    let nd: Vec<char> = needle.chars().collect();
    let eq = |a: char, b: char| a == b || a.to_lowercase().eq(b.to_lowercase());
    let mut out = String::new();
    let mut i = 0;
    while i < hay.len() {
        if i + nd.len() <= hay.len() && (0..nd.len()).all(|k| eq(hay[i + k], nd[k])) {
            out.push_str(with);
            i += nd.len();
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    out
}

fn replace_word_ci(s: &str, name: &str, with: &str) -> String {
    let hay: Vec<char> = s.chars().collect();
    let nd: Vec<char> = name.chars().collect();
    let eq = |a: char, b: char| a == b || a.to_lowercase().eq(b.to_lowercase());
    let mut out = String::new();
    let mut i = 0;
    while i < hay.len() {
        let hit = i + nd.len() <= hay.len()
            && (0..nd.len()).all(|k| eq(hay[i + k], nd[k]))
            && (i == 0 || !is_word(hay[i - 1]))
            && (i + nd.len() == hay.len() || !is_word(hay[i + nd.len()]));
        if hit {
            out.push_str(with);
            i += nd.len();
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    out
}

/// `token=...`, `Bearer ...`, `X-Buriti-Token: ...`, `api_key=...`: the value after the marker is dropped.
fn redact_key_values(s: &str) -> String {
    const MARKS: [&str; 7] = ["bearer ", "token=", "token:", "token\":", "key=", "authorization:", "password="];
    let lower = s.to_lowercase();
    // the lowercase string must have the same byte length for the offsets to be valid
    if lower.len() != s.len() {
        return s.to_string();
    }
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        let mut matched = None;
        for m in MARKS {
            if lower.as_bytes()[i..].starts_with(m.as_bytes()) {
                matched = Some(m.len());
                break;
            }
        }
        match matched {
            Some(n) => {
                out.push_str(&s[i..i + n]);
                let mut j = i + n;
                while j < s.len() && (s.as_bytes()[j] == b' ' || s.as_bytes()[j] == b'"') {
                    out.push(s.as_bytes()[j] as char);
                    j += 1;
                }
                let start = j;
                while j < s.len() && !s.as_bytes()[j].is_ascii_whitespace() && !b"\"'&,;)}]".contains(&s.as_bytes()[j]) {
                    j += 1;
                }
                if j > start {
                    out.push_str("<secret>");
                }
                i = j;
            }
            None => {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn redact_emails(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let local = |ch: char| ch.is_alphanumeric() || "._%+-".contains(ch);
    let dom = |ch: char| ch.is_alphanumeric() || ".-".contains(ch);
    let mut out: Vec<char> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if c[i] == '@' {
            let mut a = out.len();
            while a > 0 && local(out[a - 1]) {
                a -= 1;
            }
            let mut b = i + 1;
            while b < c.len() && dom(c[b]) {
                b += 1;
            }
            let domain: String = c[i + 1..b].iter().collect();
            let domain = domain.trim_end_matches(['.', '-']);
            if a < out.len() && domain.contains('.') && !domain.starts_with('.') {
                out.truncate(a);
                out.extend("<email>".chars());
                i += 1 + domain.chars().count();
                continue;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out.into_iter().collect()
}

fn private_host(h: &str, p: &Private) -> bool {
    let h = h.trim_matches(['[', ']']).to_lowercase();
    h == "localhost"
        || !h.contains('.')
        || h.chars().all(|c| c.is_ascii_digit() || c == '.')
        || h.contains(':')
        || [".local", ".lan", ".internal", ".home", ".localdomain", ".corp", ".intranet"].iter().any(|s| h.ends_with(s))
        || p.names.iter().any(|n| n.len() >= 3 && h.contains(&n.to_lowercase()))
}

/// `scheme://user:pass@host:port/path?query#fragment` -> private hosts become `<host>`, user info, query and fragment are cut.
fn redact_urls(s: &str, p: &Private) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(pos) = rest.find("://") {
        let before = &rest[..pos];
        let scheme_len = before.chars().rev().take_while(|c| c.is_ascii_alphanumeric() || "+.-".contains(*c)).count();
        let scheme_start = pos - scheme_len; // scheme chars are ASCII: bytes == chars
        let after = &rest[pos + 3..];
        let end = after.find(|c: char| c.is_whitespace() || "\"')]}`".contains(c)).unwrap_or(after.len());
        let url = &after[..end];
        let scheme = rest[scheme_start..pos].to_lowercase();
        out.push_str(&rest[..scheme_start]);
        if scheme == "file" {
            out.push_str("<path>");
        } else {
            out.push_str(&rest[scheme_start..pos + 3]);
            let cut = url.find(['?', '#']).unwrap_or(url.len());
            let (main, tail) = url.split_at(cut);
            let auth_end = main.find('/').unwrap_or(main.len());
            let (auth, path) = main.split_at(auth_end);
            let host_port = auth.rsplit('@').next().unwrap_or(auth);
            let host = if host_port.starts_with('[') { host_port.split(']').next().unwrap_or(host_port) } else { host_port.split(':').next().unwrap_or(host_port) };
            let port = host_port.strip_prefix(host).unwrap_or("");
            let had_userinfo = auth.contains('@');
            if private_host(host, p) {
                out.push_str("<host>");
            } else {
                out.push_str(host);
                if !had_userinfo {
                    out.push_str(port);
                }
            }
            out.push_str(path);
            if tail.starts_with('?') {
                out.push_str("?<query>");
            }
        }
        rest = &after[end..];
    }
    out.push_str(rest);
    out
}

const UNIX_ROOTS: [&str; 22] = [
    "home", "Users", "root", "mnt", "media", "tmp", "var", "private", "opt", "usr", "etc", "run", "srv", "Volumes", "proc", "nix", "snap", "Library",
    "Applications", "data", "storage", "sdcard",
];
const KEEP_EXT: [&str; 4] = ["rs", "js", "gguf", "html"];

fn path_replacement(path: &str) -> String {
    let base = path.rsplit(['/', '\\']).next().unwrap_or("");
    match base.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && KEEP_EXT.contains(&ext) && stem.chars().all(|c| c.is_alphanumeric() || "_-.".contains(c)) => format!("<path>/{base}"),
        _ => "<path>".to_string(),
    }
}

/// Absolute paths (`C:\...`, `\\server\share`, `/home/...`, `/Users/...`, `~/...`) become `<path>`; the file name stays only for
/// source and model files (`server.rs`, `model.gguf`), and a trailing `:line:col` stays.
fn redact_paths(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    let n = c.len();
    let stop = |ch: char| ch.is_whitespace() || "\"'<>|*?`".contains(ch);
    while i < n {
        let prev_ok = i == 0 || !(c[i - 1].is_alphanumeric() || c[i - 1] == '.' || c[i - 1] == '<');
        let win = i + 2 < n && c[i].is_ascii_alphabetic() && c[i + 1] == ':' && (c[i + 2] == '\\' || c[i + 2] == '/') && (i == 0 || !c[i - 1].is_alphanumeric());
        let unc = i + 2 < n && c[i] == '\\' && c[i + 1] == '\\' && (c[i + 2].is_alphanumeric() || c[i + 2] == '?' || c[i + 2] == '.') && prev_ok;
        let tilde = i + 1 < n && c[i] == '~' && (c[i + 1] == '/' || c[i + 1] == '\\') && prev_ok;
        let unix = prev_ok && c[i] == '/' && {
            let seg: String = c[i + 1..].iter().take_while(|ch| **ch != '/' && !stop(**ch)).collect();
            UNIX_ROOTS.contains(&seg.as_str()) && i + 1 + seg.chars().count() < n && c[i + 1 + seg.chars().count()] == '/'
        };
        if win || unc || tilde || unix {
            let mut j = i;
            loop {
                while j < n && !stop(c[j]) {
                    j += 1;
                }
                // a Windows path may hold single spaces (a user name with a space): go on when the next word has a separator
                if (win || unc) && j + 1 < n && c[j] == ' ' && !stop(c[j + 1]) {
                    let mut k = j + 1;
                    let mut sep = false;
                    while k < n && !stop(c[k]) {
                        if c[k] == '\\' || c[k] == '/' {
                            sep = true;
                        }
                        k += 1;
                    }
                    if sep {
                        j += 1;
                        continue;
                    }
                }
                break;
            }
            let mut end = j;
            while end > i && ".,;:)]}".contains(c[end - 1]) {
                end -= 1;
            }
            let mut path: String = c[i..end].iter().collect();
            // ":12:34" after the file name is kept
            let mut suffix = String::new();
            loop {
                match path.rfind(':') {
                    Some(k) if k > 1 && !path[k + 1..].is_empty() && path[k + 1..].chars().all(|d| d.is_ascii_digit()) => {
                        suffix = format!("{}{}", &path[k..], suffix);
                        path.truncate(k);
                    }
                    _ => break,
                }
            }
            out.push_str(&path_replacement(&path));
            out.push_str(&suffix);
            out.extend(c[end..j].iter());
            i = j;
        } else {
            out.push(c[i]);
            i += 1;
        }
    }
    out
}

fn redact_ips(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let n = c.len();
    let mut out = String::new();
    let mut i = 0;
    while i < n {
        // IPv4: d{1,3}(.d{1,3}){3}
        if c[i].is_ascii_digit() && (i == 0 || !(c[i - 1].is_ascii_digit() || c[i - 1] == '.' && i >= 2 && c[i - 2].is_ascii_digit())) {
            let mut j = i;
            let mut groups = 0;
            loop {
                let st = j;
                while j < n && c[j].is_ascii_digit() && j - st < 3 {
                    j += 1;
                }
                if j == st {
                    break;
                }
                groups += 1;
                if groups == 4 {
                    break;
                }
                if j < n && c[j] == '.' && j + 1 < n && c[j + 1].is_ascii_digit() {
                    j += 1;
                } else {
                    break;
                }
            }
            if groups == 4 && (j >= n || !c[j].is_ascii_digit()) {
                out.push_str("<ip>");
                i = j;
                continue;
            }
        }
        // IPv6: hex groups and colons with "::" or 8 groups
        if c[i].is_ascii_hexdigit() || c[i] == ':' {
            let mut j = i;
            while j < n && (c[j].is_ascii_hexdigit() || c[j] == ':') {
                j += 1;
            }
            let tok: String = c[i..j].iter().collect();
            let colons = tok.matches(':').count();
            if (i == 0 || !is_word(c[i - 1])) && (j >= n || !is_word(c[j])) && colons >= 2 && tok.len() >= 5 && (tok.contains("::") || colons >= 7) {
                out.push_str("<ip>");
                i = j;
                continue;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

fn is_hex_dash(s: &str, lens: &[usize]) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    parts.len() == lens.len() && parts.iter().zip(lens).all(|(p, l)| p.len() == *l && p.chars().all(|c| c.is_ascii_hexdigit()))
}

/// Long opaque strings (keys, hashes, base64) and UUIDs.
fn redact_blobs(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let n = c.len();
    let mut out = String::new();
    let mut i = 0;
    let blob = |ch: char| ch.is_ascii_alphanumeric() || ch == '_' || ch == '+' || ch == '=';
    while i < n {
        if c[i].is_ascii_alphanumeric() && (i == 0 || !blob(c[i - 1])) {
            let mut j = i;
            while j < n && blob(c[j]) {
                j += 1;
            }
            let run: String = c[i..j].iter().collect();
            if run.len() >= 32 && run.chars().any(|d| d.is_ascii_digit()) {
                out.push_str("<secret>");
                i = j;
                continue;
            }
            // UUID 8-4-4-4-12
            let mut k = i;
            while k < n && (c[k].is_ascii_hexdigit() || c[k] == '-') {
                k += 1;
            }
            let tok: String = c[i..k].iter().collect();
            if tok.len() == 36 && is_hex_dash(&tok, &[8, 4, 4, 4, 12]) {
                out.push_str("<secret>");
                i = k;
                continue;
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

/// The whole cleaning, in the order that matters: exact secrets, key/value secrets, e-mails, URLs, home folders, paths, names, IPs,
/// opaque strings. Idempotent. Input is capped (the dialog and the routes cap it too).
pub fn redact(text: &str, p: &Private) -> String {
    let mut s: String = text.chars().take(INPUT_MAX).collect();
    for sec in p.secrets.iter().filter(|x| x.len() >= 4) {
        s = s.replace(sec.as_str(), "<secret>");
    }
    s = redact_key_values(&s);
    s = redact_emails(&s);
    s = redact_urls(&s, p);
    let mut dirs: Vec<&String> = p.dirs.iter().filter(|d| d.len() >= 3).collect();
    dirs.sort_by_key(|d| std::cmp::Reverse(d.len()));
    for d in dirs {
        s = replace_exact(&s, d, "~", cfg!(windows));
        // the same folder with the other separator
        s = replace_exact(&s, &d.replace('\\', "/"), "~", cfg!(windows));
    }
    s = redact_paths(&s);
    for name in p.names.iter().filter(|n| n.chars().count() >= 3) {
        s = replace_word_ci(&s, name, "<user>");
    }
    s = redact_ips(&s);
    redact_blobs(&s)
}

/// Quoted segments of a message may hold user text (a JSON parse error quotes the text it failed on): they stay only when short and
/// identifier-like (`'foo'`, `"err_x"`), else `<text>`.
pub fn scrub_quotes(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let n = c.len();
    let mut out = String::new();
    let mut i = 0;
    while i < n {
        let q = c[i];
        if (q == '"' || q == '\'' || q == '`') && (i == 0 || !c[i - 1].is_alphanumeric()) {
            if let Some(off) = (i + 1..n).find(|&k| c[k] == q && (k + 1 >= n || !c[k + 1].is_alphanumeric())) {
                let inner: String = c[i + 1..off].iter().collect();
                let ident = !inner.is_empty()
                    && inner.chars().count() <= 30
                    && inner.chars().next().is_some_and(|f| f.is_alphabetic() || f == '_' || f == '$')
                    && inner.chars().all(|d| d.is_alphanumeric() || "_$.:-".contains(d));
                out.push(q);
                out.push_str(if ident { &inner } else { "<text>" });
                out.push(q);
                i = off + 1;
                continue;
            }
        }
        out.push(q);
        i += 1;
    }
    out
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max).collect();
        t.push('…');
        t
    }
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ---------------------------------------------------------------------------------------------- events and the report text

/// One thing the page (or the crash record) saw. Only these fields are read; bodies of requests and answers are never captured.
#[derive(Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct Event {
    /// error | rejection | http | network | code | crash
    pub kind: String,
    pub code: String,
    pub msg: String,
    pub stack: String,
    pub status: u32,
    pub method: String,
    pub path: String,
    /// seconds before the report
    pub ago: u32,
}

fn clean_msg(s: &str, p: &Private) -> String {
    clip(&one_line(&redact(&scrub_quotes(s), p)), MSG_MAX)
}

/// An API path without the query and with random ids replaced (`/api/chats/<id>`).
fn clean_path(s: &str, p: &Private) -> String {
    let main = s.split(['?', '#']).next().unwrap_or("");
    let segs: Vec<String> = main
        .split('/')
        .map(|seg| if seg.len() >= 12 && seg.chars().any(|c| c.is_ascii_digit()) { ":id".to_string() } else { seg.to_string() })
        .collect();
    clip(&redact(&segs.join("/"), p), 80)
}

fn frames(stack: &str, p: &Private) -> Vec<String> {
    stack
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .take(STACK_FRAMES)
        .map(|l| clip(&one_line(&redact(l, p)), FRAME_MAX))
        .collect()
}

/// The function name (or message) of the top frame, without line numbers: stable between versions and machines.
fn top_frame_key(ev: &Event) -> String {
    let first = ev.stack.lines().map(|l| l.trim()).find(|l| !l.is_empty() && !l.starts_with("Error") && !l.contains("TypeError:") && !l.to_lowercase().starts_with("uncaught"));
    match first {
        Some(l) => {
            // "at fn (url:1:2)" -> fn ; "fn@url:1:2" -> fn ; "src/x.rs:10:5" -> src/x.rs
            let l = l.strip_prefix("at ").unwrap_or(l);
            let name = l.split(['@', '(']).next().unwrap_or(l).trim();
            let name = name.split(':').next().unwrap_or(name);
            name.rsplit(['/', '\\']).next().unwrap_or(name).trim().to_string()
        }
        None => String::new(),
    }
}

/// 8 hex characters: hash of the error code (or kind and message without digits) and the top stack frame. The same bug gives the
/// same fingerprint on every machine, so the title makes duplicates easy to find.
pub fn fingerprint(ev: &Event) -> String {
    let what = if !ev.code.is_empty() {
        ev.code.clone()
    } else {
        let m: String = scrub_quotes(&ev.msg).chars().filter(|c| !c.is_ascii_digit()).collect();
        format!("{}:{}", ev.kind, one_line(&m))
    };
    let mut h = Sha256::new();
    h.update(what.as_bytes());
    h.update([0]);
    h.update(top_frame_key(ev).as_bytes());
    h.finalize().iter().take(4).map(|b| format!("{b:02x}")).collect()
}

fn event_line(ev: &Event, p: &Private) -> String {
    let mut l = format!("-{}s {}", ev.ago, if ev.kind.is_empty() { "event".to_string() } else { clip(&ev.kind, 16) });
    if !ev.method.is_empty() || !ev.path.is_empty() {
        l.push_str(&format!(" {} {}", clip(&ev.method, 8), clean_path(&ev.path, p)));
    }
    if ev.status != 0 {
        l.push_str(&format!(" status {}", ev.status));
    }
    if !ev.code.is_empty() {
        l.push_str(&format!(" {}", clip(&redact(&ev.code, p), 60)));
    }
    if !ev.msg.is_empty() {
        l.push_str(&format!(": {}", clean_msg(&ev.msg, p)));
    }
    l
}

/// The facts about the machine and the settings (no paths: only the model FILE name).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Sys {
    pub system: String,
    pub ram: String,
    pub version: String,
    pub engine: String,
    pub processor: String,
    pub model: String,
}

impl Sys {
    pub fn collect(engine_kind: &str, processor: &str, model_path: &str, p: &Private) -> Sys {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        let gb = (sys.total_memory() as f64 / 1_073_741_824.0).round().max(1.0) as u64;
        Self::from_parts(std::env::consts::OS, gb, engine_kind, processor, model_path, p)
    }

    /// Values are EXACTLY the option labels of `problem.yml` (a test checks them), so the form preselects them.
    pub fn from_parts(os: &str, ram_gb: u64, engine_kind: &str, processor: &str, model_path: &str, p: &Private) -> Sys {
        let model_file = model_path.rsplit(['/', '\\']).find(|s| !s.is_empty()).unwrap_or("");
        Sys {
            system: match os {
                "windows" => "Windows",
                "linux" => "Linux",
                "macos" => "macOS",
                _ => "Other",
            }
            .into(),
            ram: format!("{ram_gb} GB"),
            version: env!("CARGO_PKG_VERSION").into(),
            engine: match engine_kind {
                "native" => "Buriti's own engine",
                "llama" => "llama.cpp",
                _ => "Do not know",
            }
            .into(),
            processor: match processor {
                "auto" => "Automatic",
                "cpu" => "CPU",
                "gpu" => "GPU",
                _ => "Do not know",
            }
            .into(),
            model: clip(&redact(model_file, p), 120),
        }
    }

    /// The lines of the "system" block of the dialog (`key: value`).
    pub fn block(&self) -> String {
        format!(
            "System: {}\nRAM: {}\nBuriti version: {}\nEngine: {}\nProcessor: {}\nModel: {}\nArchitecture: {}",
            self.system,
            self.ram,
            self.version,
            self.engine,
            self.processor,
            self.model,
            std::env::consts::ARCH
        )
    }
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Blocks {
    pub system: String,
    pub error: String,
    pub stack: String,
    pub events: String,
}

#[derive(Serialize, Debug)]
pub struct Prepared {
    pub fingerprint: String,
    pub title: String,
    pub blocks: Blocks,
    pub search_url: String,
}

/// Builds the editable blocks of the dialog from the raw events (the LAST one is the error being reported).
pub fn prepare(events: &[Event], sys: &Sys, p: &Private) -> Prepared {
    let events: Vec<&Event> = events.iter().rev().take(MAX_EVENTS).collect::<Vec<_>>().into_iter().rev().collect();
    let main = events.last().map(|e| (*e).clone()).unwrap_or_default();
    let fp = fingerprint(&main);
    let label = if !main.code.is_empty() { redact(&main.code, p) } else { clip(&clean_msg(&main.msg, p), 50) };
    let label = if label.is_empty() { "error".to_string() } else { label };
    // the version goes first, in English, so an issue shows at once which build it is about
    let title = format!("[Buriti {}] Problem: {} ({fp})", env!("CARGO_PKG_VERSION"), clip(&label, 60));
    let mut error = format!("Fingerprint: {fp}\nKind: {}\n", if main.kind.is_empty() { "error".to_string() } else { clip(&main.kind, 16) });
    if !main.code.is_empty() {
        error.push_str(&format!("Code: {}\n", clip(&redact(&main.code, p), 60)));
    }
    if main.status != 0 {
        error.push_str(&format!("HTTP status: {}\n", main.status));
    }
    if !main.path.is_empty() {
        error.push_str(&format!("Request: {} {}\n", clip(&main.method, 8), clean_path(&main.path, p)));
    }
    error.push_str(&format!("Message: {}", clean_msg(&main.msg, p)));
    let stack = frames(&main.stack, p).join("\n");
    let ev_lines: Vec<String> = events.iter().map(|e| event_line(e, p)).collect();
    Prepared {
        search_url: format!("{ISSUES_URL}?q={}", pct_encode(&fp)),
        fingerprint: fp,
        title,
        blocks: Blocks { system: sys.block(), error, stack, events: ev_lines.join("\n") },
    }
}

// ---------------------------------------------------------------------------------------------- the link

/// Percent-encoding of every byte but the unreserved ones (UTF-8 bytes of non-ASCII text included).
pub fn pct_encode(s: &str) -> String {
    let mut o = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

/// The inverse, for tests and for the page check (invalid sequences are kept as they are).
pub fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut o = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 3 <= b.len() && s.is_char_boundary(i + 1) && s.is_char_boundary(i + 3) {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                o.push(v);
                i += 3;
                continue;
            }
        }
        o.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&o).into_owned()
}

#[derive(Serialize, Debug, Clone)]
pub struct Link {
    pub url: String,
    /// the form was filled with a shortened text: the page copies `text` to the clipboard when the user clicks
    pub clipboard: bool,
    /// the complete text (the same as the dialog, in the order of the form)
    pub text: String,
    pub length: usize,
}

fn form_labels() -> [(&'static str, &'static str); 9] {
    [
        ("what", "What happened?"),
        ("steps", "Steps to repeat it"),
        ("system", "System"),
        ("ram", "Amount of RAM"),
        ("version", "Buriti version"),
        ("engine", "Engine in use"),
        ("processor", "Processor chosen (Settings)"),
        ("model", "Model"),
        ("log", "Messages or logs (optional)"),
    ]
}

fn full_text(title: &str, fields: &[(&str, String)]) -> String {
    let mut t = format!("{title}\n");
    for (id, label) in form_labels() {
        if let Some((_, v)) = fields.iter().find(|(k, _)| *k == id) {
            if !v.trim().is_empty() {
                t.push_str(&format!("\n### {label}\n{v}\n"));
            }
        }
    }
    t
}

fn url_of(title: &str, fields: &[(&str, String)]) -> String {
    let mut u = format!("{NEW_ISSUE_URL}?template={TEMPLATE}&title={}", pct_encode(title));
    for (id, _) in form_labels() {
        if let Some((_, v)) = fields.iter().find(|(k, _)| *k == id) {
            if !v.trim().is_empty() {
                u.push_str(&format!("&{id}={}", pct_encode(v)));
            }
        }
    }
    u
}

/// Longest prefix of `s` (cut at a line, else at a character) whose link fits; the cut text ends with a marker.
fn shorten_to_fit(title: &str, fields: &mut Vec<(&str, String)>, id: &str, limit: usize) {
    let idx = fields.iter().position(|(k, _)| *k == id);
    let Some(idx) = idx else { return };
    let full = fields[idx].1.clone();
    let chars: Vec<char> = full.chars().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        fields[idx].1 = format!("{}\n[...]", chars[..mid].iter().collect::<String>());
        if url_of(title, fields).len() <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut cut: String = chars[..lo].iter().collect();
    if let Some(nl) = cut.rfind('\n') {
        if nl > cut.len() / 2 {
            cut.truncate(nl);
        }
    }
    fields[idx].1 = if lo == 0 { String::new() } else { format!("{cut}\n[...]") };
}

/// The address of the prefilled form. When the whole text does not fit in `limit` characters the log is shortened first (the
/// stack trace is its longest part), then, if that is not enough, the body only asks to paste the clipboard.
/// Whenever something was cut `clipboard` is true and `text` holds everything.
pub fn build_link(title: &str, fields: &[(&str, String)], limit: usize) -> Link {
    let text = full_text(title, fields);
    let mut f: Vec<(&str, String)> = fields.iter().cloned().collect();
    let mut clipboard = false;
    if url_of(title, &f).len() > limit {
        clipboard = true;
        shorten_to_fit(title, &mut f, "log", limit);
        if url_of(title, &f).len() > limit {
            // minimal body: the structured short fields and a note
            f.retain(|(k, _)| ["system", "ram", "version", "engine", "processor"].contains(k));
            f.push(("what", PASTE_NOTE.to_string()));
        }
        if url_of(title, &f).len() > limit {
            f.retain(|(k, _)| *k == "what");
            let short_title: String = title.chars().take(60).collect();
            let url = url_of(&short_title, &f);
            return Link { length: url.len(), url, clipboard: true, text };
        }
    }
    let url = url_of(title, &f);
    Link { length: url.len(), url, clipboard, text }
}

/// The dialog's final state, as edited by the user.
#[derive(Deserialize, Default, Debug)]
#[serde(default)]
pub struct LinkRequest {
    pub title: String,
    pub what: String,
    pub system: String,
    pub error: String,
    pub stack: String,
    pub events: String,
    pub include_system: bool,
    pub include_stack: bool,
    pub include_events: bool,
}

/// Parses the "system" block back into form fields (unknown lines are ignored).
fn system_fields(block: &str) -> Vec<(&'static str, String)> {
    let mut out = vec![];
    for line in block.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let id = match k.trim().to_lowercase().as_str() {
            "system" => "system",
            "ram" => "ram",
            "buriti version" => "version",
            "engine" => "engine",
            "processor" => "processor",
            "model" => "model",
            _ => continue,
        };
        out.push((id, v.trim().to_string()));
    }
    out
}

/// Everything the user left in the dialog is cleaned AGAIN here (a token pasted by hand must not get into the link).
pub fn link_from_request(r: &LinkRequest, p: &Private) -> Link {
    let title = clip(&one_line(&redact(&r.title, p)), 100);
    let mut fields: Vec<(&str, String)> = vec![("what", redact(&r.what, p).trim().to_string())];
    if fields[0].1.is_empty() {
        fields[0].1 = "(see the details below)".into();
    }
    if r.include_system {
        for (k, v) in system_fields(&r.system) {
            fields.push((k, clip(&redact(&v, p), 120)));
        }
    }
    let mut log = redact(&r.error, p).trim().to_string();
    if r.include_stack && !r.stack.trim().is_empty() {
        log.push_str(&format!("\n\nStack:\n{}", redact(&r.stack, p).trim()));
    }
    if r.include_events && !r.events.trim().is_empty() {
        log.push_str(&format!("\n\nRecent events:\n{}", redact(&r.events, p).trim()));
    }
    fields.push(("log", log.trim().to_string()));
    build_link(&title, &fields, URL_LIMIT)
}

// ---------------------------------------------------------------------------------------------- crash records

static CRASH_DIR: OnceLock<PathBuf> = OnceLock::new();
static CRASH_PRIVATE: OnceLock<Mutex<Private>> = OnceLock::new();
pub const CRASH_KEEP: usize = 5;
pub const CRASH_FILE_MAX: usize = 4096;

pub fn crash_dir(home: &Path) -> PathBuf {
    home.join("crash")
}

/// A redacted record of a panic: time, version, OS, message (quoted text removed) and source location. No content, no backtrace.
pub fn crash_record(message: &str, location: &str, thread: &str, now_unix: u64, p: &Private) -> Value {
    json!({
        "time": now_unix,
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "thread": clip(&redact(thread, p), 40),
        "message": clean_msg(message, p),
        "location": clip(&redact(location, p), 120),
    })
}

/// Writes a record into `dir` and keeps only the newest `CRASH_KEEP` files, each at most `CRASH_FILE_MAX` bytes.
pub fn write_crash(dir: &Path, rec: &Value) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut text = serde_json::to_string(rec).unwrap_or_default();
    if text.len() > CRASH_FILE_MAX {
        text = json!({"time": rec["time"], "version": rec["version"], "message": "record too large"}).to_string();
    }
    let t = rec["time"].as_u64().unwrap_or(0);
    // a counter keeps two panics of the same second apart
    let mut n = 0;
    let file = loop {
        let f = dir.join(format!("crash-{t:012}-{n}.json"));
        if !f.exists() {
            break f;
        }
        n += 1;
    };
    crate::fsafe::write_atomic_with(&file, text.as_bytes(), true)?;
    let mut all = crash_files(dir);
    while all.len() > CRASH_KEEP {
        let _ = std::fs::remove_file(all.remove(0));
    }
    Ok(())
}

/// Record files, oldest first (the names sort by time).
fn crash_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("crash-") && n.ends_with(".json"))).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// The newest record as a page event, cleaned again; `None` when there is none.
pub fn last_crash(dir: &Path, p: &Private) -> Option<Value> {
    let f = crash_files(dir).pop()?;
    if std::fs::metadata(&f).ok()?.len() as usize > CRASH_FILE_MAX {
        return None;
    }
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&f).ok()?).ok()?;
    let g = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    Some(json!({
        "kind": "crash",
        "time": v.get("time").and_then(|x| x.as_u64()).unwrap_or(0),
        "version": clip(&redact(&g("version"), p), 20),
        "msg": clean_msg(&g("message"), p),
        "stack": clip(&redact(&g("location"), p), 120),
    }))
}

pub fn dismiss_crashes(dir: &Path) {
    for f in crash_files(dir) {
        let _ = std::fs::remove_file(f);
    }
}

/// Installs the panic hook (the default one still runs: the message still goes to the console). Called once from `main`, never from
/// tests: a test panic must not write into the owner's folder.
pub fn install_panic_hook(home: &Path, secrets: Vec<String>) {
    let dir = crash_dir(home);
    let _ = CRASH_DIR.set(dir.clone());
    let mut p = Private::from_env(secrets, vec![home.display().to_string()]);
    p.dirs.push(dir.display().to_string());
    let _ = CRASH_PRIVATE.set(Mutex::new(p));
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "panic".to_string()
        };
        let loc = info.location().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column())).unwrap_or_default();
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        if let (Some(dir), Some(pm)) = (CRASH_DIR.get(), CRASH_PRIVATE.get()) {
            // never panic inside the hook: a poisoned lock or a full disk just skips the record
            if let Ok(p) = pm.lock() {
                let _ = write_crash(dir, &crash_record(&msg, &loc, &thread, now, &p));
            }
        }
        default(info);
    }));
}

// ---------------------------------------------------------------------------------------------- routes

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/report/prepare", post(prepare_handler).layer(axum::extract::DefaultBodyLimit::max(128 * 1024)))
        .route("/report/link", post(link_handler).layer(axum::extract::DefaultBodyLimit::max(128 * 1024)))
        .route("/report/last-crash", get(last_crash_handler))
        .route("/report/dismiss", post(dismiss_handler))
}

async fn private_of(st: &Shared) -> Private {
    let key = st.api_key.read().await.clone();
    Private::from_env(vec![st.token.clone(), key], vec![st.paths.home.display().to_string()])
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct PrepareRequest {
    events: Vec<Event>,
    /// the box "Include my last runs (no content)" of the dialog: the last 20 runs of the run log as compact lines
    include_runlog: bool,
}

async fn prepare_handler(State(st): State<Shared>, Json(r): Json<PrepareRequest>) -> Result<Json<Value>, (StatusCode, String)> {
    if r.events.is_empty() {
        return Err((StatusCode::BAD_REQUEST, coded("err_report_bad", &[], "The report has no event.")));
    }
    let p = private_of(&st).await;
    let s = st.settings.read().await.clone();
    // the report names the engine that really served (the automatic fall back to llama.cpp keeps the saved choice)
    #[allow(unused_mut)]
    let mut used = crate::fallback::effective(&st.engines, &s).engine_kind;
    #[cfg(test)]
    if std::env::var("BURITI_PLANT_A28_ENGINEKIND").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|ek| ek == 2) {
        used = s.engine_kind.clone();
    }
    let sys = Sys::collect(&used, &s.processor, &s.model_path, &p);
    // the last runs only when the user ticked the box (A36-RUNLOG); without it nothing of the log is in a report
    let runs = crate::runlog::report_lines_global(r.include_runlog, RUNS_IN_REPORT).await;
    Ok(Json(serde_json::to_value(append_runs(prepare(&r.events, &sys, &p), &runs, &p)).unwrap_or(Value::Null)))
}

/// How many runs a report carries when the user asks for them.
pub const RUNS_IN_REPORT: usize = 20;

/// Adds the lines of the run log (time, source, kind, engine, processor, tokens, speed, result; no model name, no path) to the events
/// block, cleaned like every other line of the report. No lines, no change.
pub fn append_runs(mut p: Prepared, runs: &[String], private: &Private) -> Prepared {
    if runs.is_empty() {
        return p;
    }
    let lines: Vec<String> = runs.iter().map(|l| clip(&one_line(&redact(l, private)), 200)).collect();
    if !p.blocks.events.is_empty() {
        p.blocks.events.push_str("\n\n");
    }
    p.blocks.events.push_str("Last runs (no content):\n");
    p.blocks.events.push_str(&lines.join("\n"));
    p
}

async fn link_handler(State(st): State<Shared>, Json(r): Json<LinkRequest>) -> Json<Value> {
    let p = private_of(&st).await;
    Json(serde_json::to_value(link_from_request(&r, &p)).unwrap_or(Value::Null))
}

async fn last_crash_handler(State(st): State<Shared>) -> Json<Value> {
    let p = private_of(&st).await;
    Json(last_crash(&crash_dir(&st.paths.home), &p).unwrap_or(Value::Null))
}

async fn dismiss_handler(State(st): State<Shared>) -> Json<Value> {
    dismiss_crashes(&crash_dir(&st.paths.home));
    Json(json!({"ok": true}))
}

#[cfg(test)]
mod tests;
