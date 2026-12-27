//! The list of MCP servers and what the owner allowed, in one file encrypted with the key of the history (`<data>/mcp.bin`:
//! `"BMC1" + nonce(12) + ChaCha20-Poly1305(json)`), because it holds tokens (values of variables and headers). Also: which servers can be added and what the
//! consent to start a program covers. No version and no migration (nobody uses the format yet).

use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use reqwest::{
    header::{HeaderName, HeaderValue},
    Url,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{clean, plant, Permission};
use crate::errcode::coded;

const MAGIC: &[u8; 4] = b"BMC1";
const AAD: &[u8] = b"buriti-mcp-servers";
pub const MAX_SERVERS: usize = 20;
const MAX_ARGS: usize = 64;
const MAX_ARG: usize = 4096;
const MAX_PAIRS: usize = 32;
const MAX_SECRET: usize = 8192;

/// What the owner decided about one tool, and the fingerprint of the tool it was decided for.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Grant {
    pub permission: Permission,
    pub fingerprint: String,
    /// the tool changed after it was permitted and the owner has not decided again
    #[serde(default)]
    pub changed: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Kind {
    Stdio { program: String, args: Vec<String>, env: BTreeMap<String, String> },
    Http { url: String, headers: BTreeMap<String, String> },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Server {
    pub id: String,
    pub name: String,
    #[serde(flatten)]
    pub kind: Kind,
    /// the consent hash the owner accepted (programs only)
    #[serde(default)]
    pub consent: Option<String>,
    #[serde(default)]
    pub tools: BTreeMap<String, Grant>,
}

/// Off by default: `enabled` is false until the owner switches it on.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Store {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub servers: Vec<Server>,
}

impl Server {
    /// The values that must never appear in a text we show: a program can print its own environment.
    pub fn secrets(&self) -> Vec<String> {
        let vals: Vec<&String> = match &self.kind {
            Kind::Stdio { env, .. } => env.values().collect(),
            Kind::Http { headers, .. } => headers.values().collect(),
        };
        let mut out: Vec<String> = Vec::new();
        for v in vals {
            out.push(v.clone());
            // `Bearer <token>`: the token alone too
            if let Some((_, t)) = v.split_once(' ') {
                out.push(t.trim().to_string());
            }
        }
        out.retain(|v| v.len() >= 6);
        out.sort_by_key(|v| std::cmp::Reverse(v.len()));
        out
    }
}

/// `s` with every secret value replaced.
pub fn redact(s: &str, secrets: &[String]) -> String {
    let mut out = s.to_string();
    if !plant(4) {
        for x in secrets {
            if out.contains(x.as_str()) {
                out = out.replace(x.as_str(), "***");
            }
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------ the file

pub fn path(home: &Path) -> PathBuf {
    home.join("mcp.bin")
}

fn bad_file() -> String {
    coded("err_mcp_store", &[], "The saved list of MCP servers could not be read, so it was not changed. Move the file mcp.bin out of the data folder to start a new list.")
}

/// A missing file is an empty list; a file that cannot be read is an error and is never replaced.
pub fn load(path: &Path, cipher: &ChaCha20Poly1305) -> Result<Store, String> {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Store::default()),
        Err(_) => return Err(bad_file()),
    };
    if data.len() < 4 + 12 + 16 || &data[..4] != MAGIC {
        return Err(bad_file());
    }
    let plain = cipher.decrypt(Nonce::from_slice(&data[4..16]), Payload { msg: &data[16..], aad: AAD }).map_err(|_| bad_file())?;
    serde_json::from_slice(&plain).map_err(|_| bad_file())
}

pub fn save(path: &Path, cipher: &ChaCha20Poly1305, store: &Store) -> Result<(), String> {
    let plain = serde_json::to_vec(store).map_err(|e| e.to_string())?;
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let ct = if plant(5) {
        plain // planted: the tokens are written as they are
    } else {
        cipher.encrypt(Nonce::from_slice(&nonce), Payload { msg: &plain, aad: AAD }).map_err(|_| coded("err_encrypt", &[], "failed to encrypt"))?
    };
    let mut out = Vec::with_capacity(16 + ct.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ct);
    crate::fsafe::write_atomic_secret(path, &out).map_err(|e| {
        let d = crate::server::io_kind_text(&e);
        coded("err_mcp_save", &[&d], format!("The list of MCP servers could not be saved: {d}"))
    })
}

// ------------------------------------------------------------------------------------------------ adding a server

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct NewServer {
    pub name: String,
    pub kind: String,
    pub program: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: String,
    pub headers: BTreeMap<String, String>,
}

fn field(what: &str, en: &str) -> String {
    coded("err_mcp_field", &[what], format!("This value cannot be used: {what}. {en}"))
}

fn has_control(s: &str) -> bool {
    s.chars().any(char::is_control)
}

/// The last part of a path of any system, in lower case.
fn base_name(p: &str) -> String {
    p.rsplit(['/', '\\']).next().unwrap_or("").to_ascii_lowercase()
}

/// The stem of a program name (`node.exe` -> `node`).
fn stem(p: &str) -> String {
    let b = base_name(p);
    b.strip_suffix(".exe").map(str::to_string).unwrap_or(b)
}

const SHELLS: [&str; 17] =
    ["cmd", "command", "powershell", "pwsh", "sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh", "busybox", "wscript", "cscript", "mshta", "rundll32"];

/// Programs that fetch code from the internet and run it.
const RUNNERS: [&str; 18] = [
    "npx", "npm", "pnpm", "pnpx", "yarn", "bun", "bunx", "uvx", "uv", "pip", "pipx", "deno", "docker", "podman", "npx-cli.js", "npm-cli.js", "nerdctl", "go",
];

/// The package runner that this command uses, if any: the program itself or an argument (`node .../npx-cli.js`, `python -m pip`).
pub fn runner_of(program: &str, args: &[String]) -> Option<String> {
    let known = |s: &str| RUNNERS.iter().find(|r| **r == s).map(|r| r.to_string());
    known(&stem(program)).or_else(|| args.iter().find_map(|a| known(&stem(a)).filter(|r| r != "go")))
}

/// Checks the program: a full local path, not a script of the command prompt, not a shell. The file has to exist.
pub fn check_program(program: &str) -> Result<(), String> {
    let p = Path::new(program);
    if program.is_empty() || program.len() > MAX_ARG || has_control(program) {
        return Err(field("program", "Write the full path of the program."));
    }
    let base = base_name(program);
    // the system drops dots and spaces at the end of a name: `x.bat.` is `x.bat`
    let tail = base.trim_end_matches(['.', ' ']);
    if !plant(6) && (tail.ends_with(".bat") || tail.ends_with(".cmd")) {
        return Err(coded(
            "err_mcp_batch",
            &[],
            "Files that end in .bat or .cmd are not accepted: Windows runs them through the command prompt, which can read an argument as a second command. Choose the program that the file starts (for npx: node.exe, with the path of npx-cli.js as the first argument).",
        ));
    }
    if SHELLS.contains(&stem(program).as_str()) && !plant(7) {
        return Err(coded("err_mcp_shell", &[], "A command prompt or shell is not accepted as the program: choose the program of the MCP server itself."));
    }
    crate::fsafe::local_abs_path(p)?;
    if !plant(8) && !p.is_absolute() {
        return Err(coded("err_mcp_absolute", &[], "Write the full path of the program (for example C:\\Program Files\\nodejs\\node.exe or /usr/bin/node). A name alone could start another program with the same name."));
    }
    if cfg!(windows) && !(base.ends_with(".exe") && !base.contains(':')) {
        return Err(coded("err_mcp_exe", &[], "On Windows the program must be a file that ends in .exe."));
    }
    if !p.is_file() {
        return Err(missing(program));
    }
    Ok(())
}

fn missing(program: &str) -> String {
    coded("err_mcp_missing", &[program], format!("The program was not found: {program}"))
}

fn is_loopback(url: &Url) -> bool {
    match url.host_str() {
        Some("localhost") => true,
        Some(h) => h.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()),
        None => false,
    }
}

pub(super) fn url_is_loopback(url: &Url) -> bool {
    is_loopback(url)
}

/// https to any host; http only to this computer.
pub fn check_url(s: &str) -> Result<Url, String> {
    let u = Url::parse(s.trim()).map_err(|_| field("address", "Write a full address that starts with https://."))?;
    if s.len() > MAX_ARG || !u.username().is_empty() || u.password().is_some() || u.fragment().is_some() || u.host_str().is_none() {
        return Err(field("address", "Leave out user names, passwords and the part after #."));
    }
    match u.scheme() {
        "https" => Ok(u),
        "http" if is_loopback(&u) || plant(9) => Ok(u),
        "http" => Err(coded("err_mcp_http", &[], "An address with http:// is accepted only for a server on this computer (127.0.0.1 or localhost). Use https:// for any other server.")),
        _ => Err(field("address", "Write a full address that starts with https://.")),
    }
}

/// Headers that the protocol or the connection sets: the owner cannot replace them.
fn reserved_header(n: &str) -> bool {
    n.starts_with("mcp-")
        || n.starts_with("proxy-")
        || matches!(n, "host" | "content-length" | "content-type" | "accept" | "accept-encoding" | "connection" | "transfer-encoding" | "te" | "upgrade" | "trailer" | "expect" | "origin" | "last-event-id")
}

fn check_headers(h: &BTreeMap<String, String>) -> Result<(), String> {
    if h.len() > MAX_PAIRS {
        return Err(field("headers", "There are too many."));
    }
    let mut seen: Vec<String> = Vec::new();
    for (k, v) in h {
        let low = k.to_ascii_lowercase();
        if HeaderName::from_bytes(k.as_bytes()).is_err() || HeaderValue::from_str(v).is_err() || v.len() > MAX_SECRET || reserved_header(&low) || seen.contains(&low) {
            return Err(field(&clean::line(k, 60), "This header cannot be set."));
        }
        seen.push(low);
    }
    Ok(())
}

fn check_env(e: &BTreeMap<String, String>) -> Result<(), String> {
    if e.len() > MAX_PAIRS {
        return Err(field("variables", "There are too many."));
    }
    for (k, v) in e {
        let ok = !k.is_empty() && k.len() <= 128 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') && !k.as_bytes()[0].is_ascii_digit();
        if !ok || v.len() > MAX_SECRET || has_control(v) {
            return Err(field(&clean::line(k, 60), "This variable cannot be set."));
        }
    }
    Ok(())
}

fn new_id(name: &str, taken: &[Server]) -> String {
    let mut base: String = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            base.push(c.to_ascii_lowercase());
        } else if !base.is_empty() && !base.ends_with('-') {
            base.push('-');
        }
        if base.len() >= 32 {
            break;
        }
    }
    let base = base.trim_end_matches('-');
    let base = if base.is_empty() { "server" } else { base };
    let free = |id: &str| !taken.iter().any(|s| s.id == id);
    if free(base) {
        return base.to_string();
    }
    (2..).map(|i| format!("{base}-{i}")).find(|id| free(id)).unwrap_or_else(|| "server".into())
}

/// Checks what the owner typed. Nothing is started and nothing is contacted.
pub fn make(n: &NewServer, taken: &[Server]) -> Result<Server, String> {
    if taken.len() >= MAX_SERVERS {
        return Err(coded("err_mcp_many", &[&MAX_SERVERS.to_string()], format!("There can be at most {MAX_SERVERS} MCP servers. Remove one first.")));
    }
    let name = clean::line(n.name.trim(), 60).trim().to_string();
    if name.is_empty() {
        return Err(field("name", "Give the server a name."));
    }
    let kind = match n.kind.as_str() {
        "stdio" => {
            let program = n.program.trim().to_string();
            check_program(&program)?;
            if n.args.len() > MAX_ARGS || n.args.iter().any(|a| a.len() > MAX_ARG || has_control(a)) {
                return Err(field("arguments", "There are too many, or one is too long or has a line break."));
            }
            check_env(&n.env)?;
            Kind::Stdio { program, args: n.args.clone(), env: n.env.clone() }
        }
        "http" => {
            let url = check_url(&n.url)?.to_string();
            check_headers(&n.headers)?;
            Kind::Http { url, headers: n.headers.clone() }
        }
        _ => return Err(field("kind", "Choose a program or an address.")),
    };
    Ok(Server { id: new_id(&name, taken), name, kind, consent: None, tools: BTreeMap::new() })
}

// ------------------------------------------------------------------------------------------------ the consent to start a program

/// What the confirmation shows, and the hash of exactly that.
#[derive(Serialize, Clone, Debug)]
pub struct Confirm {
    pub program: String,
    /// where a link leads, when the path is one
    pub resolved: Option<String>,
    pub args: Vec<String>,
    /// arguments that are files of this computer: Buriti does not check what is inside them
    pub arg_files: Vec<String>,
    pub env_names: Vec<String>,
    pub sha256: String,
    pub runner: Option<String>,
    pub hash: String,
}

/// The open program file. On Windows nobody can write or replace the file while this is held, so what was hashed is what starts. Other systems have no
/// such lock: there a program replaced in the moment between the check and the start is not noticed.
pub struct Pinned {
    _f: File,
}

pub fn consent_hash(program: &str, args: &[String], env_names: &[String], sha256: &str) -> String {
    let (na, ne) = (args.len().to_string(), env_names.len().to_string());
    let mut parts: Vec<&[u8]> = vec![program.as_bytes(), na.as_bytes()];
    if !plant(10) {
        parts.extend(args.iter().map(|a| a.as_bytes()));
    }
    parts.push(ne.as_bytes());
    if !plant(11) {
        parts.extend(env_names.iter().map(|e| e.as_bytes()));
    }
    if !plant(12) {
        parts.push(sha256.as_bytes());
    }
    clean::hash_parts(&parts)
}

/// Reads the program file and says what a start would run. Blocking work.
pub fn confirm(program: &str, args: &[String], env: &BTreeMap<String, String>) -> Result<(Confirm, Pinned), String> {
    check_program(program)?;
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        o.share_mode(1); // FILE_SHARE_READ: no writing, renaming or deleting meanwhile
    }
    let mut f = o.open(program).map_err(|_| missing(program))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|_| missing(program))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let sha256 = clean::hex(&h.finalize());
    let shown = |p: &Path| p.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let resolved = std::fs::canonicalize(program).ok().map(|p| shown(&p)).filter(|r| !same_path(r, program));
    let env_names: Vec<String> = env.keys().cloned().collect();
    let arg_files = args.iter().filter(|a| Path::new(a).is_absolute() && !crate::fsafe::is_non_local_spelling(a) && Path::new(a).is_file()).cloned().collect();
    let hash = consent_hash(program, args, &env_names, &sha256);
    let c = Confirm { program: program.to_string(), resolved, args: args.to_vec(), arg_files, env_names, sha256, runner: runner_of(program, args), hash };
    Ok((c, Pinned { _f: f }))
}

fn same_path(a: &str, b: &str) -> bool {
    if cfg!(windows) {
        a.replace('/', "\\").eq_ignore_ascii_case(&b.replace('/', "\\"))
    } else {
        a == b
    }
}
