//! "Check for a new version" (owner, 2026-12-30): a button in Settings asks ONE fixed public file whether a newer build of Buriti exists for
//! this system and, only after the person confirms in a window, downloads it, checks it, replaces the program file and starts again.
//!
//! Nothing here runs by itself: no check at the start, no timer, no check in the background. The only network requests are the two the
//! person asked for (the small list, then the file), both to the fixed release `latest` of the project's public repository.
//!
//! The list (`latest.json`, written by the publishing workflow next to the files): for every file its version, the day it was published,
//! its size and its SHA-256. A system whose build failed keeps its older file and its older line, so the answer is per system.
//!
//! What protects the person:
//! - the addresses are fixed in the code; a request cannot name another one (the test switch `BURITI_UPDATE_BASE` only accepts loopback);
//! - https to the sites of `netfail::HOSTS` only (the same client and redirect rule as every other download);
//! - the size and the SHA-256 of the list are checked before a byte of the new file is kept; a larger body stops the download;
//! - THE PROOF OF ORIGIN: a GitHub artifact attestation of the file (a Sigstore bundle published beside it) must verify with this
//!   program's own code (`attest.rs`): the certificate chain up to the Sigstore root compiled in, the workflow `publish-latest.yml` of the
//!   project's public repository as the signer, the signature over a statement that names the SHA-256 of the downloaded file, and the
//!   entry of the public transparency log. Without it the file is discarded before it is ever started;
//! - never a version that is not newer than the running one (no downgrade);
//! - the new file is started once with `--version` and must print the version of the list before anything is replaced;
//! - the running file is renamed to `<name>.old`, the new one takes its place, and if that second step fails the old name comes back;
//!   models, chats and settings are in the data folder and are never touched;
//! - the two routes are for the owner only (loopback and the session token; never a device of the private network).
//!
//! What it does NOT give: the files carry no Windows or Apple signature (owner decision of 2026-12-22), so SmartScreen and Gatekeeper still
//! warn about a file downloaded by hand; and the proof says WHICH workflow of WHICH repository published the file, not that its source is good.
//!
//! Not covered: a program installed where the user cannot write (the error says so and names the download page), a package manager's copy,
//! and a development build (`cfg(buriti_dev)`), which only checks.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::errcode::{coded, coded_owned};

/// The fixed release of the public repository (the same address the download page links to).
const BASE: &str = "https://github.com/brunoPetrim/buriti-public/releases/download/latest/";
const LIST: &str = "latest.json";
/// The list is a few hundred bytes for six files; anything larger is not the list.
const LIST_MAX: usize = 64 * 1024;
/// No build of the program is near this size (the largest is about 60 MB); a line that asks for more is refused.
const FILE_MAX: u64 = 400 * 1024 * 1024;
/// The attestation of a file is published beside it under this name (one Sigstore bundle per line; about 14 KB each).
pub const PROOF_SUFFIX: &str = ".sigstore.json";
const PROOF_MAX: u64 = 512 * 1024;
/// Set for the program that starts after an update: the process it has to wait for before it takes the data folder.
pub const FROM_ENV: &str = "BURITI_UPDATED_FROM";

/// One file of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub version: String,
    pub date: String,
    pub sha256: String,
    pub bytes: u64,
}

/// `x.y.z` as numbers; anything else is not a version of this project.
pub fn parse_version(s: &str) -> Option<(u32, u32, u32)> {
    let mut it = s.trim().split('.');
    let mut n = || -> Option<u32> {
        let p = it.next()?;
        (!p.is_empty() && p.len() <= 6 && p.bytes().all(|b| b.is_ascii_digit())).then(|| p.parse().ok()).flatten()
    };
    let v = (n()?, n()?, n()?);
    it.next().is_none().then_some(v)
}

/// Is `candidate` a later version than `current`? Unreadable versions are never newer.
pub fn newer(current: &str, candidate: &str) -> bool {
    match (parse_version(current), parse_version(candidate)) {
        (Some(a), Some(b)) => {
            if plant(1) {
                b != a
            } else {
                b > a
            }
        }
        _ => false,
    }
}

/// The file of the release for this system and processor; `None` where no ready-made build exists.
pub fn asset_for(os: &str, arch: &str) -> Option<&'static str> {
    Some(match (os, arch) {
        ("windows", "x86_64") => "buriti-windows-x64.exe",
        ("windows", "aarch64") => "buriti-windows-arm64.exe",
        ("linux", "x86_64") => "buriti-linux-x64.tar.gz",
        ("linux", "aarch64") => "buriti-linux-arm64.tar.gz",
        ("macos", "aarch64") => "buriti-macos-arm64.tar.gz",
        ("macos", "x86_64") => "buriti-macos-x64.tar.gz",
        _ => return None,
    })
}

fn is_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10 && b[4] == b'-' && b[7] == b'-' && b.iter().enumerate().all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

/// The line of `name` in the text of the list. Every field is checked: a list that is not exactly what the workflow writes is refused.
pub fn entry_of(text: &str, name: &str) -> Result<Option<Entry>, String> {
    let bad = |why: &str| coded("err_update_list", &[why], format!("The list of versions could not be read ({why})."));
    let v: Value = serde_json::from_str(text).map_err(|_| bad("not JSON"))?;
    if v["schema"].as_u64() != Some(1) {
        return Err(bad("unknown layout"));
    }
    let Some(f) = v["files"].get(name) else { return Ok(None) };
    let s = |k: &str| f[k].as_str().unwrap_or("").to_string();
    let e = Entry { version: s("version"), date: s("date"), sha256: s("sha256").to_ascii_lowercase(), bytes: f["bytes"].as_u64().unwrap_or(0) };
    if parse_version(&e.version).is_none() {
        return Err(bad("version"));
    }
    if !is_date(&e.date) {
        return Err(bad("date"));
    }
    if !(e.sha256.len() == 64 && e.sha256.bytes().all(|b| b.is_ascii_hexdigit())) && !plant(2) {
        return Err(bad("SHA-256"));
    }
    if (e.bytes == 0 || e.bytes > FILE_MAX) && !plant(3) {
        return Err(bad("size"));
    }
    Ok(Some(e))
}

/// What the check answers: `{state, current, version?, date?, size_mb?, can_apply, why?}`.
/// `state`: `current` (nothing newer), `available`, `no_build` (no ready-made file for this system).
pub fn verdict(current: &str, entry: Option<&Entry>, dev: bool) -> Value {
    match entry {
        None => json!({ "state": "no_build", "current": current, "can_apply": false }),
        Some(e) if newer(current, &e.version) => json!({
            "state": "available", "current": current, "version": e.version, "date": e.date,
            "size_mb": (e.bytes as f64 / 1_048_576.0 * 10.0).round() / 10.0,
            "can_apply": !dev, "why": if dev { Value::from("dev") } else { Value::Null },
        }),
        Some(e) => json!({ "state": "current", "current": current, "version": e.version, "date": e.date, "can_apply": false }),
    }
}

/// The address of a file of the release. The test switch replaces the base only with a loopback http address (as `BURITI_HF_BASE`).
fn url_of(file: &str) -> String {
    if let Ok(b) = std::env::var("BURITI_UPDATE_BASE") {
        if let Ok(u) = reqwest::Url::parse(&b) {
            let loopback = matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
            if u.scheme() == "http" && loopback {
                return format!("{}/{file}", b.trim_end_matches('/'));
            }
        }
    }
    format!("{BASE}{file}")
}

async fn body_limited(http: &reqwest::Client, url: &str, max: u64, mut sink: impl FnMut(&[u8]) -> Result<(), String>) -> Result<u64, String> {
    use futures_util::StreamExt;
    let resp = crate::netfail::within(url, http.get(url).send()).await?.map_err(|e| crate::netfail::from_reqwest(url, &e))?;
    let resp = crate::netfail::screen(url, resp)?;
    let resp = resp.error_for_status().map_err(|e| coded("err_server_error", &[&e.to_string()], format!("the server answered with an error: {e}")))?;
    let mut stream = resp.bytes_stream();
    let mut done = 0u64;
    loop {
        // a server that stops sending is not waited for longer than a minute
        let next = tokio::time::timeout(std::time::Duration::from_secs(60), stream.next()).await.map_err(|_| coded("err_update_stall", &[], "The download stopped for a minute; nothing was changed. Try again."))?;
        let Some(c) = next else { break };
        let c = c.map_err(|e| crate::netfail::from_reqwest(url, &e))?;
        done += c.len() as u64;
        if done > max {
            return Err(coded("err_update_size", &[], "The file is larger than the list says; it was discarded."));
        }
        sink(&c)?;
    }
    Ok(done)
}

/// The line of this system in the list of the release.
pub async fn fetch_entry(http: &reqwest::Client) -> Result<Option<Entry>, String> {
    let Some(name) = asset_for(std::env::consts::OS, std::env::consts::ARCH) else { return Ok(None) };
    let mut text = Vec::new();
    body_limited(http, &url_of(LIST), LIST_MAX as u64, |c| {
        text.extend_from_slice(c);
        Ok(())
    })
    .await?;
    entry_of(&String::from_utf8_lossy(&text), name)
}

/// `GET /api/update/check`.
pub async fn check(http: &reqwest::Client) -> Result<Value, String> {
    let e = fetch_entry(http).await?;
    Ok(verdict(env!("CARGO_PKG_VERSION"), e.as_ref(), cfg!(buriti_dev)))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The names used beside the program file.
fn side(exe: &Path, suffix: &str) -> PathBuf {
    let mut n = exe.file_name().map(|s| s.to_os_string()).unwrap_or_default();
    n.push(suffix);
    exe.with_file_name(n)
}

/// The program file out of what was downloaded: the file itself on Windows, the single entry `buriti` of the `.tar.gz` elsewhere.
/// Only a regular file with exactly that name is taken; nothing else of the archive is written anywhere.
pub fn unpack(download: &Path, asset: &str, out: &Path) -> Result<(), String> {
    let bad = |why: &str| coded("err_update_pack", &[why], format!("The downloaded file is not a Buriti package ({why}); it was discarded."));
    if !asset.ends_with(".tar.gz") {
        std::fs::rename(download, out).map_err(|e| e.to_string())?;
        return Ok(());
    }
    let f = std::fs::File::open(download).map_err(|e| e.to_string())?;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(f));
    for entry in ar.entries().map_err(|_| bad("not a tar.gz"))? {
        let mut entry = entry.map_err(|_| bad("not a tar.gz"))?;
        let name = entry.path().map_err(|_| bad("entry name"))?.to_string_lossy().into_owned();
        let plain = entry.header().entry_type().is_file();
        if (name == "buriti" || (plant(4) && name.ends_with("buriti"))) && plain {
            if entry.header().size().unwrap_or(u64::MAX) > FILE_MAX {
                return Err(bad("size"));
            }
            let mut w = std::fs::File::create(out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut w).map_err(|e| e.to_string())?;
            drop(w);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(out, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
            }
            return Ok(());
        }
    }
    Err(bad("no program inside"))
}

/// Replace `exe` by `new`: the running file becomes `<exe>.old` and the new one takes its name. When the second step fails the first is
/// undone, so the program that is running is never left without its file.
pub fn swap(exe: &Path, new: &Path) -> Result<(), String> {
    let old = side(exe, ".old");
    let _ = std::fs::remove_file(&old);
    let ro = |e: std::io::Error| coded("err_update_folder", &[&e.to_string()], format!("Buriti cannot replace its own file in this folder ({e}). Download the new version from the page of the project."));
    std::fs::rename(exe, &old).map_err(ro)?;
    let second = if plant(5) { Err(std::io::Error::other("planted")) } else { std::fs::rename(new, exe) };
    if let Err(e) = second {
        if !plant(6) {
            let _ = std::fs::rename(&old, exe);
        }
        return Err(ro(e));
    }
    Ok(())
}

/// The real check of `install`: the bundle must prove that the file with this SHA-256 was published by the publishing workflow of the
/// project's public repository (`attest.rs`).
fn proof_of_origin(bundles: &str, sha256: &str) -> Result<(), String> {
    let root = crate::attest::Root::embedded()?;
    crate::attest::verify_any(bundles, sha256, &crate::attest::Policy::buriti(), &root).map(|_| ())
}

/// What the new file prints for `--version`, within 20 s (it is the first time the downloaded file runs, after its SHA-256 was checked).
fn version_of(file: &Path) -> Result<String, String> {
    let mut cmd = std::process::Command::new(file);
    cmd.arg("--version").stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).env_remove(FROM_ENV);
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if t0.elapsed() > std::time::Duration::from_secs(20) => {
                let _ = child.kill();
                return Err("no answer in 20 s".into());
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
            Err(e) => return Err(e.to_string()),
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Does the text of `--version` name exactly `version`? ("buriti 0.9.10" or "0.9.10"; "0.9.100" is another version.)
pub fn says_version(printed: &str, version: &str) -> bool {
    printed.split(|c: char| c.is_whitespace()).any(|w| w == version || w.strip_prefix('v') == Some(version))
}

/// Download, check, unpack, try and replace. `exe` is the running program file; `probe` starts the new file with `--version`.
/// `url` is the address of the file (fixed by `url_of`; a parameter only so that a test can name a loopback server). Returns the version that is now in place. Every file this makes beside the program is removed again on a failure.
pub async fn install(http: &reqwest::Client, url: &str, exe: &Path, asset: &str, e: &Entry, prove: impl Fn(&str, &str) -> Result<(), String>, probe: impl Fn(&Path) -> Result<String, String>) -> Result<String, String> {
    let part = side(exe, ".update.part");
    let new = side(exe, ".update.new");
    let clean = |p: &Path| {
        let _ = std::fs::remove_file(p);
    };
    clean(&part);
    clean(&new);
    let res = async {
        let mut file = std::fs::File::create(&part).map_err(|err| coded("err_update_folder", &[&err.to_string()], format!("Buriti cannot write in its own folder ({err}). Download the new version from the page of the project.")))?;
        let mut hasher = Sha256::new();
        let done = body_limited(http, url, e.bytes, |c| {
            use std::io::Write;
            hasher.update(c);
            file.write_all(c).map_err(|err| err.to_string())
        })
        .await?;
        drop(file);
        let got = hex(&hasher.finalize());
        if (done != e.bytes || got != e.sha256) && !plant(7) {
            return Err(coded("err_sha", &[&e.sha256, &got], format!("SHA-256 does not match (expected {}, got {got}). File discarded.", e.sha256)));
        }
        // the proof of origin, BEFORE the new file is started for the first time: the attestation published beside the file
        let mut proof = Vec::new();
        body_limited(http, &format!("{url}{PROOF_SUFFIX}"), PROOF_MAX, |c| {
            proof.extend_from_slice(c);
            Ok(())
        })
        .await
        .map_err(|why| coded_owned("err_update_proof", vec![crate::errcode::english(&why)], format!("The proof of origin of the new version could not be read ({}); nothing was changed.", crate::errcode::english(&why))))?;
        if !plant(9) {
            prove(&String::from_utf8_lossy(&proof), &e.sha256).map_err(|why| coded_owned("err_update_proof", vec![why.clone()], format!("The new version was not accepted: {why}. Nothing was changed.")))?;
        }
        unpack(&part, asset, &new)?;
        let printed = probe(&new).map_err(|why| coded("err_update_start", &[&why], format!("The new version did not start on this computer ({why}); the current one was kept.")))?;
        if !says_version(&printed, &e.version) && !plant(8) {
            return Err(coded("err_update_start", &[&printed], format!("The new file is not version {} (it says: {printed}); the current one was kept.", e.version)));
        }
        swap(exe, &new)?;
        Ok(e.version.clone())
    }
    .await;
    clean(&part);
    if res.is_err() {
        clean(&new);
    }
    res
}

/// `POST /api/update/apply {version}`: the list is read again here (what the page saw is not trusted), the version asked for must still be
/// the one of the list and newer than this program; then `install`, and the new program is started in place of this one.
pub async fn apply(http: &reqwest::Client, asked: &str) -> Result<Value, String> {
    if cfg!(buriti_dev) {
        return Err(coded("err_update_dev", &[], "This is a development build: it checks for a new version but does not replace itself."));
    }
    let asset = asset_for(std::env::consts::OS, std::env::consts::ARCH).ok_or_else(|| coded("err_update_none", &[], "There is no ready-made build of Buriti for this system."))?;
    let e = fetch_entry(http).await?.ok_or_else(|| coded("err_update_none", &[], "There is no ready-made build of Buriti for this system."))?;
    if e.version != asked || !newer(env!("CARGO_PKG_VERSION"), &e.version) {
        return Err(coded("err_update_changed", &[], "The version on the project's page changed since the check. Check again."));
    }
    let exe = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|err| err.to_string())?;
    let v = install(http, &url_of(asset), &exe, asset, &e, proof_of_origin, version_of).await?;
    restart_soon(exe);
    Ok(json!({ "ok": true, "version": v, "restarting": true }))
}

/// Start the program file that is now in place, with the same arguments, and end this process a moment after the answer left.
fn restart_soon(exe: PathBuf) {
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(800));
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(std::env::args_os().skip(1)).env(FROM_ENV, std::process::id().to_string());
        match cmd.spawn() {
            Ok(_) => std::process::exit(0),
            Err(e) => eprintln!("[update] the new version is in place but could not be started ({e}); start Buriti again by hand"),
        }
    });
}

/// Called at the very start of the program. After an update: waits (at most 30 s) for the process that started this one to end, so that
/// the data folder and the port are free; the variable is removed so that no child inherits it. Always: removes the file of the previous
/// version left beside the program, when there is one and it can be removed.
pub fn at_start() {
    if let Some(pid) = std::env::var(FROM_ENV).ok().and_then(|v| v.parse::<u32>().ok()) {
        std::env::remove_var(FROM_ENV);
        let t0 = std::time::Instant::now();
        while crate::instance::pid_alive(pid) && t0.elapsed() < std::time::Duration::from_secs(30) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        if let Ok(exe) = std::env::current_exe() {
            let _ = std::fs::remove_file(side(&exe, ".old"));
        }
    }
}

#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

/// Planted bugs (tests only): 1 any other version counts as newer (a downgrade), 2 a SHA-256 of any shape, 3 any size, 4 an entry of any
/// folder of the archive, 5 the second rename fails, 6 and the first is not undone, 7 the hash is not compared, 8 the printed version is
/// not compared, 9 the proof of origin is not asked for.
#[cfg(test)]
fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A73_UPD").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[path = "update_proof.rs"]
pub mod proof; // `buriti --verify-proof <file> <bundle.json>`: the same check, asked for by the publishing workflow (round a74)

#[cfg(test)]
#[path = "update_tests.rs"]
mod tests;
