//! `/v1/files` (a70, ROADMAP 134): a program sends a file once and cites it by its id in later requests. The shapes follow the OpenAI Files API
//! (`openai-python` main, `resources/files.py` and `types/file_object.py`) and, for a client that sends `anthropic-version`, the Anthropic one
//! (platform.claude.com, "Files API"); both read on 2026-12-28.
//!
//! - `POST /v1/files` (form with `file` and `purpose`), `GET /v1/files`, `GET /v1/files/{id}`, `GET /v1/files/{id}/content`, `DELETE /v1/files/{id}`.
//! - `resolve` changes the parts of a request that cite a file into the parts the chat core already reads: `file` in chat completions,
//!   `input_file` and `input_image` with `file_id` in responses, `image` and `document` with a `file` source in messages. The content can also come in
//!   the request itself (`file_data`). Nothing is fetched from an address.
//! - Kinds: PNG, JPEG, WAV, PDF, DOCX and text, told by the content and never by the name. Anything else is refused when it is sent, not later.
//!   PDF and DOCX are read by the same child processes as the attachments of the page (`attach.rs`), through the same lanes (`heavy.rs`).
//!
//! On disk (`<data>/api-files`): `<hex>.meta` (name, size, purpose, times), `<hex>.data` and, after the first use of a PDF or DOCX, `<hex>.text`.
//! Each one is sealed like the conversations (same key, ChaCha20-Poly1305); the id and the ending are associated data, so a file under another name
//! does not open. A file always has an end date (the request's own, or the days of the settings), and there is a limit of files and of bytes. Owner of this computer only: the network gate
//! refuses these routes, and a request that comes from the network cannot cite an id.
//!
//! Test-only planted defects (`BURITI_PLANT_A70_API`, `metrics::plant`): 10 the content is written in clear, 11 a file whose time is over is still
//! given, 12 no limit of files, 13 the network may cite an id, 14 a delete leaves the content behind, 15 the fence around a text is always three
//! ticks, 16 the id is not part of the seal, 17 the network gate opens the routes (`lan.rs`), 18 no limit of bytes, 19 the question and the text of
//! the file are glued together, 20 the list of the Settings page answers the network, 21 the days of the settings are ignored, 22 a number of days out
//! of range is accepted, 23 the days of the settings win over the time that the request asked for, 24 "delete all" leaves the contents, 25 the network
//! gate opens the routes of the page (`lan.rs`).

use std::{collections::HashMap, path::PathBuf, time::Duration};

use axum::{
    body::Bytes,
    extract::{rejection::BytesRejection, DefaultBodyLimit, Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{attach, errcode::coded, metrics::plant, openai, server::Shared, transcribe};

/// The largest upload: a sound file at the limit of the transcription route, plus the form around it.
const MAX_BODY: usize = transcribe::MAX_BODY + 64 * 1024;
const MAX_FILES: usize = 200;
const MAX_TOTAL: u64 = 500 * 1024 * 1024;
/// Life of a file: 1 hour to 90 days (the longest that either API accepts).
const KEEP_SECS: std::ops::RangeInclusive<u64> = 3_600..=7_776_000;
/// Days of the setting `api_file_days`, for a client that says nothing. There is no "never": the clean-up of the store counts on an end date.
pub const DEFAULT_KEEP_DAYS: u32 = 30;
const MAX_KEEP_DAYS: u32 = 90;

/// The value of a settings file: out of range becomes a valid one, so that a file changed by hand does not lose the other settings.
pub fn clamp_days(d: u32) -> u32 {
    if d == 0 { DEFAULT_KEEP_DAYS } else { d.min(MAX_KEEP_DAYS) }
}

/// The value that the page sends: out of range is refused.
pub fn check_days(d: u32) -> Result<(), String> {
    if (1..=MAX_KEEP_DAYS).contains(&d) || plant(22) {
        return Ok(());
    }
    Err(coded("err_api_file_days", &[&MAX_KEEP_DAYS.to_string()], format!("The days to keep the files of programs must be a number from 1 to {MAX_KEEP_DAYS}.")))
}
/// Files cited in one request.
const MAX_PER_REQUEST: usize = 10;
const MAGIC: &[u8; 4] = b"BRF1";
/// Purposes of the OpenAI API that mean "input of a model".
const PURPOSES: [&str; 3] = ["user_data", "assistants", "vision"];

// ------------------------------------------------------------------------------------------------ errors

#[derive(Debug)]
pub struct Refused {
    status: StatusCode,
    msg: String,
}

fn no(status: StatusCode, msg: impl Into<String>) -> Refused {
    Refused { status, msg: msg.into() }
}
fn bad(msg: impl Into<String>) -> Refused {
    no(StatusCode::BAD_REQUEST, msg)
}
fn broken(msg: impl Into<String>) -> Refused {
    no(StatusCode::INTERNAL_SERVER_ERROR, msg)
}
fn unknown(id: &str) -> Refused {
    let id: String = id.chars().filter(|c| !c.is_control()).take(60).collect();
    no(StatusCode::NOT_FOUND, format!("No file with the id `{id}` (it may have been deleted, or its time is over)."))
}

impl Refused {
    /// The error in the shape of the API that the client speaks.
    pub fn answer(self, anthropic: bool) -> Response {
        let s = self.status.as_u16();
        if anthropic {
            let kind = match s {
                403 => "permission_error",
                404 => "not_found_error",
                413 => "request_too_large",
                503 => "overloaded_error",
                500.. => "api_error",
                _ => "invalid_request_error",
            };
            return crate::anthropic::err(self.status, kind, self.msg);
        }
        openai::oai_err(self.status, if s >= 500 { "server_error" } else { "invalid_request_error" }, self.msg)
    }
}

// ------------------------------------------------------------------------------------------------ kinds

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Png,
    Jpeg,
    Wav,
    Pdf,
    Docx,
    Text,
}

impl Kind {
    fn mime(self) -> &'static str {
        match self {
            Kind::Png => "image/png",
            Kind::Jpeg => "image/jpeg",
            Kind::Wav => "audio/wav",
            Kind::Pdf => "application/pdf",
            Kind::Docx => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            Kind::Text => "text/plain",
        }
    }

    /// The limit that the reader of this kind has.
    fn max_bytes(self) -> usize {
        match self {
            Kind::Png | Kind::Jpeg => crate::image::MAX_FILE_BYTES,
            Kind::Wav => transcribe::MAX_BODY,
            Kind::Pdf | Kind::Docx | Kind::Text => attach::MAX_FILE_BYTES,
        }
    }
}

/// What the content is, with its size checked. The name only separates a DOCX from the other files that are a zip inside.
fn kind_of(name: &str, data: &[u8]) -> Result<Kind, Refused> {
    if data.is_empty() {
        return Err(bad("The file is empty."));
    }
    let kind = if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Kind::Png
    } else if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Kind::Jpeg
    } else if data.len() >= 12 && data.starts_with(b"RIFF") && &data[8..12] == b"WAVE" {
        Kind::Wav
    } else if data.starts_with(b"%PDF-") {
        Kind::Pdf
    } else if data.starts_with(b"PK\x03\x04") && name.to_ascii_lowercase().ends_with(".docx") {
        Kind::Docx
    } else if !data.contains(&0) && std::str::from_utf8(data).is_ok() {
        Kind::Text
    } else if data[..data.len().min(1024)].windows(5).any(|w| w == b"%PDF-") {
        Kind::Pdf // some PDFs have a few bytes before the header (`attach::process_pdf` takes them too)
    } else {
        return Err(bad("This type of file cannot be read here. Send a PNG or JPEG picture, a WAV sound, a PDF, a DOCX, or text in UTF-8."));
    };
    if data.len() > kind.max_bytes() {
        return Err(no(StatusCode::PAYLOAD_TOO_LARGE, format!("The file is too large (limit of {} MB for this type).", kind.max_bytes() / (1024 * 1024))));
    }
    Ok(kind)
}

/// A title in one line: no control characters, at most 200 characters.
fn one_line(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(200).collect::<String>().trim().to_string()
}

/// A name to show: the last part of a path, in one line. Never used to open anything.
fn clean_name(s: &str) -> String {
    let n = one_line(s.rsplit(['/', '\\']).next().unwrap_or(""));
    if n.is_empty() { "file".into() } else { n }
}

// ------------------------------------------------------------------------------------------------ the store

#[derive(Serialize, Deserialize, Clone, Debug)]
struct Meta {
    id: String,
    filename: String,
    bytes: u64,
    purpose: String,
    kind: Kind,
    /// milliseconds, so that files sent in the same second keep their order
    created_ms: u64,
    /// unix seconds
    expires_at: u64,
}

impl Meta {
    fn openai(&self) -> Value {
        json!({ "id": self.id, "object": "file", "bytes": self.bytes, "created_at": self.created_ms / 1000, "expires_at": self.expires_at, "filename": self.filename, "purpose": self.purpose, "status": "processed" })
    }

    fn anthropic(&self) -> Value {
        json!({ "id": self.id, "type": "file", "filename": self.filename, "mime_type": self.kind.mime(), "size_bytes": self.bytes, "created_at": crate::ollama::rfc3339((self.created_ms / 1000) as i64, 0), "expires_at": crate::ollama::rfc3339(self.expires_at as i64, 0), "downloadable": true })
    }

    fn shape(&self, anthropic: bool) -> Value {
        if anthropic { self.anthropic() } else { self.openai() }
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// The name on disk of an id: 24 lowercase hex digits after `file-`, nothing else (no path comes from the client).
fn stem_of(id: &str) -> Option<&str> {
    let s = id.strip_prefix("file-")?;
    (s.len() == 24 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))).then_some(s)
}

#[derive(Clone)]
struct Store {
    dir: PathBuf,
    cipher: ChaCha20Poly1305,
    max_files: usize,
    max_total: u64,
}

impl Store {
    fn of(st: &Shared) -> Store {
        Store { dir: st.paths.home.join("api-files"), cipher: st.history.cipher(), max_files: MAX_FILES, max_total: MAX_TOTAL }
    }

    fn path(&self, stem: &str, end: &str) -> PathBuf {
        self.dir.join(format!("{stem}.{end}"))
    }

    fn seal(&self, stem: &str, end: &str, plain: &[u8]) -> Result<(), Refused> {
        let fail = |e: std::io::Error| broken(format!("Could not store the file: {}.", crate::server::io_kind_text(&e)));
        let aad = if plant(16) { String::new() } else { format!("api-file:{stem}.{end}") };
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|e| broken(format!("no source of randomness: {e}")))?;
        let sealed = self.cipher.encrypt(Nonce::from_slice(&nonce), Payload { msg: plain, aad: aad.as_bytes() }).map_err(|_| broken("Could not encrypt the file."))?;
        let mut out = Vec::with_capacity(16 + sealed.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&sealed);
        if plant(10) {
            out.extend_from_slice(plain);
        }
        crate::fsafe::write_atomic_private(&self.path(stem, end), &out).map_err(fail)
    }

    /// `None` = not there, or sealed with another key or under another name.
    fn open(&self, stem: &str, end: &str) -> Option<Vec<u8>> {
        let b = std::fs::read(self.path(stem, end)).ok()?;
        if b.len() < 16 || &b[..4] != MAGIC {
            return None;
        }
        let aad = if plant(16) { String::new() } else { format!("api-file:{stem}.{end}") };
        self.cipher.decrypt(Nonce::from_slice(&b[4..16]), Payload { msg: &b[16..], aad: aad.as_bytes() }).ok()
    }

    fn meta(&self, stem: &str) -> Option<Meta> {
        serde_json::from_slice(&self.open(stem, "meta")?).ok()
    }

    fn drop_files(&self, stem: &str) -> std::io::Result<()> {
        let gone = |end: &str| match std::fs::remove_file(self.path(stem, end)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
        // the content first: when it cannot be deleted the file stays in the list and the client is told
        if !plant(14) {
            gone("data")?;
            gone("text")?;
        }
        gone("meta")
    }

    /// Deletes the files whose time is over and what an interrupted write left. The caller holds the lock.
    fn purge(&self, now: u64) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let age = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).unwrap_or_default();
            let (stem, end) = name.rsplit_once('.').unwrap_or((name.as_str(), ""));
            match end {
                "meta" => match self.meta(stem) {
                    Some(m) if m.expires_at > now => {}
                    Some(_) => drop(self.drop_files(stem)),
                    // sealed with a key that is gone: nobody can read it, and its end date is not known
                    None if age.as_secs() > *KEEP_SECS.end() => drop(self.drop_files(stem)),
                    None => {}
                },
                "data" | "text" if age.as_secs() > 3_600 && !self.path(stem, "meta").exists() => drop(std::fs::remove_file(e.path())),
                "tmp" if age.as_secs() > 3_600 => drop(std::fs::remove_file(e.path())),
                _ => {}
            }
        }
    }

    fn lock(&self) -> Result<crate::fsafe::FileLock, Refused> {
        crate::fsafe::lock(&self.dir.join("files")).map_err(broken)
    }

    /// Files and bytes on disk (counted from the content files, so an unreadable entry counts too).
    fn usage(&self) -> (usize, u64) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return (0, 0) };
        rd.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "data")).fold((0, 0), |(n, b), e| (n + 1, b + e.metadata().map(|m| m.len()).unwrap_or(0)))
    }

    fn add(&self, filename: &str, purpose: &str, keep: u64, data: &[u8], now_ms: u64) -> Result<Meta, Refused> {
        let filename = clean_name(filename);
        let kind = kind_of(&filename, data)?;
        crate::fsafe::ensure_private_dir(&self.dir).map_err(|e| broken(format!("Could not store the file: {}.", crate::server::io_kind_text(&e))))?;
        let _g = self.lock()?;
        self.purge(now_ms / 1000);
        let (n, total) = self.usage();
        if n >= self.max_files && !plant(12) {
            return Err(bad(format!("There are already {n} files here (the limit). Delete the ones you no longer need (DELETE /v1/files/<id>).")));
        }
        if total + data.len() as u64 > self.max_total && !plant(18) {
            return Err(bad(format!("The files kept here would pass the limit of {} MB. Delete the ones you no longer need (DELETE /v1/files/<id>).", self.max_total / (1024 * 1024))));
        }
        let id = openai::rand_id("file");
        let stem = stem_of(&id).ok_or_else(|| broken("Could not make an id."))?;
        let m = Meta { id: id.clone(), filename, bytes: data.len() as u64, purpose: purpose.into(), kind, created_ms: now_ms, expires_at: now_ms / 1000 + keep };
        let meta = serde_json::to_vec(&m).map_err(|e| broken(e.to_string()))?;
        // the content first: an entry in the list always has its content
        self.seal(stem, "data", data)?;
        if let Err(e) = self.seal(stem, "meta", &meta) {
            let _ = self.drop_files(stem);
            return Err(e);
        }
        Ok(m)
    }

    /// Deletes every stored file, also the ones that do not open any more. The caller holds the lock.
    fn clear(&self) -> std::io::Result<()> {
        // the entries last: when a content cannot be deleted its file stays in the list
        for ends in [&["data", "text"][..], &["meta"][..]] {
            if plant(24) && ends[0] == "data" {
                continue;
            }
            for e in std::fs::read_dir(&self.dir)?.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let ours = name.rsplit_once('.').is_some_and(|(stem, end)| ends.contains(&end) && stem_of(&format!("file-{stem}")).is_some());
                if ours {
                    std::fs::remove_file(e.path())?;
                }
            }
        }
        Ok(())
    }

    /// The entry of an id that is still valid.
    fn find(&self, id: &str, now: u64) -> Result<Meta, Refused> {
        let m = stem_of(id).and_then(|s| self.meta(s)).ok_or_else(|| unknown(id))?;
        if m.expires_at <= now && !plant(11) {
            return Err(unknown(id));
        }
        Ok(m)
    }

    fn content(&self, id: &str, now: u64) -> Result<(Meta, Vec<u8>), Refused> {
        let m = self.find(id, now)?;
        let data = stem_of(id).and_then(|s| self.open(s, "data")).ok_or_else(|| unknown(id))?;
        Ok((m, data))
    }

    fn delete(&self, id: &str, now: u64) -> Result<(), Refused> {
        self.find(id, now)?;
        let stem = stem_of(id).ok_or_else(|| unknown(id))?;
        let _g = self.lock()?;
        self.drop_files(stem).map_err(|e| broken(format!("Could not delete the file: {}.", crate::server::io_kind_text(&e))))
    }

    /// The valid entries, newest first.
    fn list(&self, now: u64) -> Vec<Meta> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return vec![] };
        let mut v: Vec<Meta> = rd
            .flatten()
            .filter_map(|e| self.meta(e.file_name().to_string_lossy().strip_suffix(".meta")?))
            .filter(|m| m.expires_at > now || plant(11))
            .collect();
        v.sort_by(|a, b| (b.created_ms, &b.id).cmp(&(a.created_ms, &a.id)));
        v
    }
}

/// Every hour, and once when the program starts: the files whose time is over leave the disk even when nobody asks for the routes.
pub fn spawn_cleaner(st: Shared) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(3_600));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            let store = Store::of(&st);
            let _ = tokio::task::spawn_blocking(move || {
                if store.dir.is_dir() {
                    if let Ok(_g) = store.lock() {
                        store.purge(now_ms() / 1000);
                    }
                }
            })
            .await;
        }
    });
}

/// Disk work, off the async threads.
async fn off<T: Send + 'static>(f: impl FnOnce() -> Result<T, Refused> + Send + 'static) -> Result<T, Refused> {
    tokio::task::spawn_blocking(f).await.unwrap_or_else(|_| Err(broken("Internal failure while handling the file.")))
}

// ------------------------------------------------------------------------------------------------ the routes

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/files", get(list).post(upload).layer(DefaultBodyLimit::max(MAX_BODY)))
        .route("/files/{id}", get(info).delete(remove))
        .route("/files/{id}/content", get(content))
}

/// Does the client speak the Anthropic API?
fn speaks_anthropic(h: &HeaderMap) -> bool {
    h.contains_key("anthropic-version")
}

/// The second lock on the door: the network gate already refuses these routes.
fn owner(h: &HeaderMap) -> Result<(), Refused> {
    if crate::lan::from_network(h) {
        return Err(no(StatusCode::FORBIDDEN, "The files are only available on the computer that runs Buriti."));
    }
    Ok(())
}

async fn upload(State(st): State<Shared>, headers: HeaderMap, raw: Result<Bytes, BytesRejection>) -> Response {
    let anthropic = speaks_anthropic(&headers);
    match store_upload(&st, &headers, raw, anthropic).await {
        Ok(m) => Json(m.shape(anthropic)).into_response(),
        Err(e) => e.answer(anthropic),
    }
}

struct Form {
    name: String,
    purpose: String,
    /// what the request asked for
    keep: Option<u64>,
    data: Vec<u8>,
}

fn read_form(raw: &[u8], boundary: &str, anthropic: bool) -> Result<Form, Refused> {
    let (mut file, mut purpose, mut keep) = (None, None, None);
    for p in transcribe::parse_multipart(raw, boundary).map_err(bad)? {
        let text = || std::str::from_utf8(p.data).map(|t| t.trim().to_string()).map_err(|_| bad(format!("The field `{}` is not text.", p.name)));
        let twice = match p.name.as_str() {
            "file" => file.replace((p.filename.clone().unwrap_or_default(), p.data.to_vec())).is_some(),
            "purpose" => purpose.replace(text()?).is_some(),
            "expires_after[anchor]" => {
                if text()? != "created_at" {
                    return Err(bad("`expires_after[anchor]` must be `created_at`."));
                }
                false
            }
            "expires_after[seconds]" | "expires_in_seconds" => {
                let n = text()?.parse::<u64>().ok().filter(|n| KEEP_SECS.contains(n)).ok_or_else(|| bad(format!("`{}` must be a number of seconds from {} to {}.", p.name, KEEP_SECS.start(), KEEP_SECS.end())))?;
                keep.replace(n).is_some()
            }
            other => return Err(bad(format!("The field `{}` is not supported.", other.chars().take(40).collect::<String>()))),
        };
        if twice {
            return Err(bad(format!("The field `{}` appears twice.", p.name)));
        }
    }
    let (name, data) = file.ok_or_else(|| bad("The field `file` is missing."))?;
    let purpose = match purpose {
        Some(p) if PURPOSES.contains(&p.as_str()) => p,
        Some(p) => return Err(bad(format!("The purpose `{}` is not supported: files here are only read by a model in a request (use `user_data`, `assistants` or `vision`); there are no batches, evaluations or training through this API.", p.chars().take(40).collect::<String>()))),
        None if anthropic => "user_data".into(),
        None => return Err(bad("The field `purpose` is missing (use `user_data`).")),
    };
    Ok(Form { name, purpose, keep, data })
}

async fn store_upload(st: &Shared, headers: &HeaderMap, raw: Result<Bytes, BytesRejection>, anthropic: bool) -> Result<Meta, Refused> {
    owner(headers)?;
    let raw = raw.map_err(|e| {
        let s = e.status();
        no(s, if s == StatusCode::PAYLOAD_TOO_LARGE { format!("The file is too large (limit of {} MB).", transcribe::MAX_BODY / (1024 * 1024)) } else { "The body could not be read.".to_string() })
    })?;
    let boundary = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(transcribe::boundary)
        .ok_or_else(|| bad("The body must be multipart/form-data with the fields `file` and `purpose`."))?;
    let store = Store::of(st);
    let days = if plant(21) { DEFAULT_KEEP_DAYS } else { clamp_days(st.settings.read().await.api_file_days) };
    let default = u64::from(days) * 86_400;
    off(move || {
        let f = read_form(&raw, &boundary, anthropic)?;
        drop(raw);
        let keep = f.keep.filter(|_| !plant(23)).unwrap_or(default);
        store.add(&f.name, &f.purpose, keep, &f.data, now_ms())
    })
    .await
}

/// One page of `all` (newest first): the entries, whether there are more, for `after`, `limit`, `order` and `purpose`.
fn page_of(mut all: Vec<Meta>, q: &HashMap<String, String>, anthropic: bool) -> Result<(Vec<Meta>, bool), Refused> {
    let (cursor, default, max) = if anthropic { (["page", "after_id"], 20, 1_000) } else { (["after", "after"], 10_000, 10_000) };
    if let Some(k) = q.keys().find(|k| !(cursor.contains(&k.as_str()) || *k == "limit" || (!anthropic && (*k == "order" || *k == "purpose")))) {
        return Err(bad(format!("The parameter `{}` is not supported.", k.chars().take(40).collect::<String>())));
    }
    let limit = match q.get("limit") {
        None => default,
        Some(l) => l.parse::<usize>().ok().filter(|n| (1..=max).contains(n)).ok_or_else(|| bad(format!("`limit` must be a number from 1 to {max}.")))?,
    };
    match q.get("order").map(String::as_str) {
        None | Some("desc") => {}
        Some("asc") => all.reverse(),
        Some(_) => return Err(bad("`order` must be `asc` or `desc`.")),
    }
    if let Some(p) = q.get("purpose") {
        all.retain(|m| m.purpose == *p);
    }
    if let Some(after) = cursor.iter().find_map(|c| q.get(*c)) {
        let at = all.iter().position(|m| m.id == *after).ok_or_else(|| unknown(after))?;
        all.drain(..=at);
    }
    let more = all.len() > limit;
    all.truncate(limit);
    Ok((all, more))
}

async fn list(State(st): State<Shared>, headers: HeaderMap, Query(q): Query<HashMap<String, String>>) -> Response {
    let anthropic = speaks_anthropic(&headers);
    let store = Store::of(&st);
    let got = match owner(&headers) {
        Ok(()) => off(move || page_of(store.list(now_ms() / 1000), &q, anthropic)).await,
        Err(e) => Err(e),
    };
    let (page, more) = match got {
        Ok(p) => p,
        Err(e) => return e.answer(anthropic),
    };
    let id = |m: Option<&Meta>| m.map(|m| m.id.clone());
    let data: Vec<Value> = page.iter().map(|m| m.shape(anthropic)).collect();
    let mut v = json!({ "data": data, "has_more": more, "first_id": id(page.first()), "last_id": id(page.last()) });
    if anthropic {
        // `next_page` is the present shape; the three fields above are those of the beta header `files-api-2025-04-14`
        v["next_page"] = json!(id(page.last()).filter(|_| more));
    } else {
        v["object"] = json!("list");
    }
    Json(v).into_response()
}

async fn info(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    let anthropic = speaks_anthropic(&headers);
    let store = Store::of(&st);
    let got = match owner(&headers) {
        Ok(()) => off(move || store.find(&id, now_ms() / 1000)).await,
        Err(e) => Err(e),
    };
    match got {
        Ok(m) => Json(m.shape(anthropic)).into_response(),
        Err(e) => e.answer(anthropic),
    }
}

async fn content(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    let store = Store::of(&st);
    let got = match owner(&headers) {
        Ok(()) => off(move || store.content(&id, now_ms() / 1000)).await,
        Err(e) => Err(e),
    };
    match got {
        Ok((m, data)) => {
            let name: String = m.filename.chars().map(|c| if c.is_ascii_alphanumeric() || "._- ()".contains(c) { c } else { '_' }).collect();
            let head = [(header::CONTENT_TYPE, m.kind.mime().to_string()), (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{name}\"")), (header::X_CONTENT_TYPE_OPTIONS, "nosniff".into()), (header::CACHE_CONTROL, "no-store".into())];
            (head, data).into_response()
        }
        Err(e) => e.answer(speaks_anthropic(&headers)),
    }
}

async fn remove(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    let anthropic = speaks_anthropic(&headers);
    let store = Store::of(&st);
    let wanted = id.clone();
    let got = match owner(&headers) {
        Ok(()) => off(move || store.delete(&wanted, now_ms() / 1000)).await,
        Err(e) => Err(e),
    };
    match got {
        Ok(()) if anthropic => Json(json!({ "id": id, "type": "file_deleted" })).into_response(),
        Ok(()) => Json(json!({ "id": id, "object": "file", "deleted": true })).into_response(),
        Err(e) => e.answer(anthropic),
    }
}

// ------------------------------------------------------------------------------------------------ the list of the Settings page

/// Routes of the page (session token, under `/api`): the person sees and deletes what programs left here, without the key of `/v1`.
pub fn page_routes() -> Router<Shared> {
    Router::new().route("/files-store", get(page_list).delete(page_clear)).route("/files-store/{id}", axum::routing::delete(page_remove))
}

type PageErr = (StatusCode, String);

fn page_owner(h: &HeaderMap) -> Result<(), PageErr> {
    if crate::lan::from_network(h) && !plant(20) {
        return Err((StatusCode::FORBIDDEN, coded("err_api_files_owner", &[], "The stored files are only available on the computer that runs Buriti.")));
    }
    Ok(())
}

fn page_err(e: Refused) -> PageErr {
    let text = if e.status == StatusCode::NOT_FOUND {
        coded("err_api_files_gone", &[], "This file is not here any more.")
    } else {
        coded("err_api_files_failed", &[&e.msg], format!("The stored files could not be read or changed: {}", e.msg))
    };
    (e.status, text)
}

/// Does `change` under the lock of the store and says what is left.
async fn page_state(st: &Shared, change: impl FnOnce(&Store) -> Result<(), Refused> + Send + 'static) -> Result<Json<Value>, PageErr> {
    let store = Store::of(st);
    off(move || {
        let now = now_ms() / 1000;
        change(&store)?;
        if store.dir.is_dir() {
            let _g = store.lock()?;
            store.purge(now);
        }
        let files: Vec<Value> = store.list(now).iter().map(|m| json!({ "id": m.id, "name": m.filename, "bytes": m.bytes, "sent": m.created_ms / 1000, "ends": m.expires_at })).collect();
        let (count, bytes) = store.usage();
        Ok(json!({ "files": files, "count": count, "bytes": bytes, "max_count": store.max_files, "max_bytes": store.max_total }))
    })
    .await
    .map(Json)
    .map_err(page_err)
}

async fn page_list(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, PageErr> {
    page_owner(&headers)?;
    page_state(&st, |_| Ok(())).await
}

async fn page_remove(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, PageErr> {
    page_owner(&headers)?;
    page_state(&st, move |s| s.delete(&id, now_ms() / 1000)).await
}

async fn page_clear(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, PageErr> {
    page_owner(&headers)?;
    page_state(&st, |s| {
        if !s.dir.is_dir() {
            return Ok(());
        }
        let _g = s.lock()?;
        s.clear().map_err(|e| broken(format!("{}.", crate::server::io_kind_text(&e))))
    })
    .await
}

// ------------------------------------------------------------------------------------------------ files cited in a request

/// Which API the request speaks: it decides how a part cites a file and what the part becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Door {
    Chat,
    Responses,
    Anthropic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Want {
    Any,
    Picture,
    Document,
}

/// A part that cites a file (`id`) or carries it (`data`, base64).
#[derive(Debug)]
struct Cited {
    id: Option<String>,
    data: Option<String>,
    name: Option<String>,
    want: Want,
}

/// What a file becomes.
enum Read {
    Text(String),
    Picture { mime: &'static str, b64: String },
    Sound { b64: String },
}

fn field(v: &Value, k: &str) -> Result<Option<String>, Refused> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(bad(format!("`{k}` must be a string."))),
    }
}

/// The file that a part cites, or `None` for a part that has nothing to do with files.
fn cited(p: &Value, door: Door) -> Result<Option<Cited>, Refused> {
    let kind = p.get("type").and_then(Value::as_str).unwrap_or("");
    let c = match (door, kind) {
        (Door::Chat, "file") => {
            let f = p.get("file").filter(|f| f.is_object()).ok_or_else(|| bad("A `file` part needs the object `file` with `file_id` or `file_data`."))?;
            Cited { id: field(f, "file_id")?, data: field(f, "file_data")?, name: field(f, "filename")?, want: Want::Any }
        }
        (Door::Responses, "input_file") => {
            if field(p, "file_url")?.is_some() {
                return Err(bad("`file_url` is not supported: this server does not fetch anything. Send the file to /v1/files and use `file_id`, or send `file_data`."));
            }
            Cited { id: field(p, "file_id")?, data: field(p, "file_data")?, name: field(p, "filename")?, want: Want::Any }
        }
        (Door::Responses, "input_image") if p.get("file_id").is_some_and(|v| !v.is_null()) => {
            if p.get("image_url").is_some_and(|v| !v.is_null()) {
                return Err(bad("An `input_image` takes `file_id` or `image_url`, not both."));
            }
            Cited { id: field(p, "file_id")?, data: None, name: None, want: Want::Picture }
        }
        (Door::Anthropic, "image" | "document") if p["source"]["type"] == "file" => {
            Cited { id: field(&p["source"], "file_id")?, data: None, name: field(p, "title")?, want: if kind == "image" { Want::Picture } else { Want::Document } }
        }
        _ => return Ok(None),
    };
    match (&c.id, &c.data) {
        (Some(_), None) | (None, Some(_)) => Ok(Some(c)),
        _ => Err(bad(format!("A `{kind}` part needs exactly one of `file_id` and `file_data`."))),
    }
}

/// The bytes of `file_data`: base64, alone or as a data URL.
fn decode(data: &str) -> Result<Vec<u8>, Refused> {
    let b64 = match data.strip_prefix("data:") {
        Some(rest) => rest.split_once(";base64,").map(|x| x.1).ok_or_else(|| bad("`file_data` must be base64 (`data:<type>;base64,...`)."))?,
        None => data,
    };
    let wrong = || bad("`file_data` is not valid base64.");
    if b64.is_empty() || b64.len() % 4 != 0 {
        return Err(wrong());
    }
    let pad = b64.bytes().rev().take(2).take_while(|&c| c == b'=').count();
    crate::image::b64_decode_exact(b64, b64.len() / 4 * 3 - pad).map_err(|_| wrong())
}

/// The readers of PDF and DOCX. A unit test cannot start this program again as the isolated reader, so it gets a stand-in that says what it was given.
#[cfg(not(test))]
fn read_document(kind: Kind, data: &[u8]) -> Result<attach::PdfText, String> {
    if kind == Kind::Pdf { attach::process_pdf(data) } else { attach::process_docx(data) }
}
#[cfg(test)]
fn read_document(kind: Kind, data: &[u8]) -> Result<attach::PdfText, String> {
    http_reads().lock().unwrap().push(data.to_vec());
    let read = |d: &[u8]| Ok(format!("the text of {} bytes", d.len()));
    if kind == Kind::Pdf { attach::process_pdf_with(data, read) } else { attach::process_docx_with(data, read) }
}
/// The documents that the stand-in read.
#[cfg(test)]
pub(crate) fn http_reads() -> &'static std::sync::Mutex<Vec<Vec<u8>>> {
    static READS: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());
    &READS
}

async fn read(st: &Shared, c: &Cited, network: bool) -> Result<(String, Read), Refused> {
    if c.id.is_some() && network && !plant(13) {
        return Err(no(StatusCode::FORBIDDEN, "`file_id` can only be used on the computer that runs Buriti; send the content itself."));
    }
    let store = Store::of(st);
    let (id, sent, name) = (c.id.clone(), c.data.clone(), c.name.clone());
    // the content, or the text that an earlier request already took out of it
    let from = store.clone();
    let (name, kind, data, known) = off(move || {
        let Some(id) = id else {
            let data = decode(sent.as_deref().unwrap_or(""))?;
            let name = clean_name(name.as_deref().unwrap_or(""));
            let kind = kind_of(&name, &data)?;
            return Ok((name, kind, data, None));
        };
        let m = from.find(&id, now_ms() / 1000)?;
        let name = name.map(|n| one_line(&n)).filter(|n| !n.is_empty()).unwrap_or(m.filename.clone());
        let text = stem_of(&id).and_then(|s| from.open(s, "text")).and_then(|t| String::from_utf8(t).ok());
        if text.is_some() {
            return Ok((name, m.kind, vec![], text));
        }
        let (m, data) = from.content(&id, now_ms() / 1000)?;
        Ok((name, m.kind, data, None))
    })
    .await?;
    if let Some(t) = known {
        return Ok((name, Read::Text(t)));
    }
    let r = match kind {
        Kind::Png | Kind::Jpeg => off(move || Ok(Read::Picture { mime: kind.mime(), b64: crate::audio::b64_encode(&data) })).await?,
        Kind::Wav => off(move || Ok(Read::Sound { b64: crate::audio::b64_encode(&data) })).await?,
        Kind::Text => {
            let t = String::from_utf8(data).map_err(|_| bad("The file is not text in UTF-8."))?;
            Read::Text(t.strip_prefix('\u{FEFF}').map(str::to_string).unwrap_or(t))
        }
        Kind::Pdf | Kind::Docx => {
            // the same lanes as the attachments of the page; the slot is kept until the reader ends, also when the client hangs up
            let Some(slot) = crate::heavy::slot(network).await else {
                return Err(no(StatusCode::SERVICE_UNAVAILABLE, "Buriti is busy reading other files. Try again in a moment."));
            };
            let stem = c.id.as_deref().and_then(stem_of).map(str::to_string);
            let text = off(move || {
                let _slot = slot;
                let t = read_document(kind, &data).map_err(|e| bad(crate::errcode::english(&e)))?;
                let text = if t.truncated { format!("{}\n[The document goes on: only its first {} characters are here.]", t.text, t.chars) } else { t.text };
                if let Some(s) = stem {
                    let _ = store.seal(&s, "text", text.as_bytes()); // only saves the next reading
                }
                Ok(text)
            })
            .await?;
            Read::Text(text)
        }
    };
    Ok((name, r))
}

/// A text as the page writes an attached file: a title and a fence longer than any run of ticks inside, because the content is data and not an
/// instruction.
fn block(name: &str, context: Option<&str>, text: &str) -> String {
    let (mut longest, mut run) = (0, 0);
    for c in text.chars() {
        run = if c == '`' { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    let fence = "`".repeat(if plant(15) { 3 } else { 3.max(longest + 1) });
    let context = context.map(|c| format!("{c}\n")).unwrap_or_default();
    format!("### File: {name}\n{context}{fence}\n{text}\n{fence}")
}

/// The part that replaces `old`. `first` and `last`: its place in the message (the chat core joins text parts with nothing between them).
fn part(door: Door, old: &Value, want: Want, name: &str, r: Read, first: bool, last: bool) -> Result<Value, Refused> {
    if want == Want::Picture && !matches!(r, Read::Picture { .. }) {
        return Err(bad("The file cited as a picture is not a PNG or JPEG."));
    }
    if want == Want::Document && !matches!(r, Read::Text(_)) {
        return Err(bad("The file cited in a `document` block is not a document (use an `image` block for a picture)."));
    }
    Ok(match (r, door) {
        (Read::Text(t), Door::Anthropic) => {
            // this door joins the blocks with an empty line by itself; a request for citations stays in the block and is refused there
            let mut b = json!({ "type": "text", "text": block(name, field(old, "context")?.as_deref(), &t) });
            if let Some(c) = old.get("citations") {
                b["citations"] = c.clone();
            }
            b
        }
        (Read::Text(t), _) => {
            let gap = |edge: bool| if edge || plant(19) { "" } else { "\n\n" };
            let text = format!("{}{}{}", gap(first), block(name, None, &t), gap(last));
            json!({ "type": if door == Door::Chat { "text" } else { "input_text" }, "text": text })
        }
        (Read::Picture { mime, b64 }, Door::Anthropic) => json!({ "type": "image", "source": { "type": "base64", "media_type": mime, "data": b64 } }),
        (Read::Picture { mime, b64 }, Door::Chat) => json!({ "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }),
        (Read::Picture { mime, b64 }, Door::Responses) => {
            let mut p = json!({ "type": "input_image", "image_url": format!("data:{mime};base64,{b64}") });
            if let Some(d) = old.get("detail").filter(|_| want == Want::Picture) {
                p["detail"] = d.clone();
            }
            p
        }
        (Read::Sound { b64 }, _) => json!({ "type": "input_audio", "input_audio": { "data": b64, "format": "wav" } }),
    })
}

/// Replaces the parts of `body` that cite a file by the parts the chat core reads. A body without them is not touched.
pub async fn resolve(st: &Shared, headers: &HeaderMap, body: &mut Value, door: Door) -> Result<(), Refused> {
    let network = crate::lan::from_network(headers);
    let list = if door == Door::Responses { "input" } else { "messages" };
    let Some(messages) = body.get_mut(list).and_then(Value::as_array_mut) else { return Ok(()) };
    let mut seen = 0;
    for m in messages {
        let user = m.get("role").and_then(Value::as_str) == Some("user");
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else { continue };
        let n = parts.len();
        for (i, p) in parts.iter_mut().enumerate() {
            let Some(c) = cited(p, door)? else { continue };
            if !user {
                return Err(bad("Files are only accepted in user messages."));
            }
            seen += 1;
            if seen > MAX_PER_REQUEST {
                return Err(bad(format!("Only {MAX_PER_REQUEST} files per request are supported.")));
            }
            let (name, r) = read(st, &c, network).await?;
            let new = part(door, p, c.want, &name, r, i == 0, i + 1 == n)?;
            *p = new;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chacha20poly1305::aead::KeyInit;

    fn store(tag: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("buriti-v1files-{tag}-{}", openai::rand_id("t")));
        Store { dir, cipher: ChaCha20Poly1305::new_from_slice(&[7u8; 32]).unwrap(), max_files: 3, max_total: 4_000 }
    }

    fn names(s: &Store) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&s.dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| !n.ends_with(".lock")).collect();
        v.sort();
        v
    }

    const T0: u64 = 1_000_000;

    fn add(s: &Store, name: &str, data: &[u8], at: u64) -> Result<Meta, Refused> {
        s.add(name, "user_data", 3_600, data, at * 1000)
    }

    #[test]
    fn a70_api_files_are_sealed_and_bound_to_their_id() {
        let s = store("seal");
        let secret = b"a private sentence of the person";
        let m = add(&s, "D:\\docs\\ana\\diary-of-ana.txt", secret, T0).unwrap();
        assert_eq!((m.filename.as_str(), m.bytes, m.kind), ("diary-of-ana.txt", secret.len() as u64, Kind::Text));
        assert_eq!(s.content(&m.id, T0).unwrap().1, secret);
        for f in names(&s) {
            let b = std::fs::read(s.dir.join(&f)).unwrap();
            for word in [&b"private"[..], b"diary", b"user_data"] {
                assert!(!b.windows(word.len()).any(|w| w == word), "{f} shows its content on disk");
            }
            assert!(!f.contains("diary"), "{f}");
        }
        // the content of one file put in the place of another does not open
        let other = add(&s, "b.txt", b"other", T0).unwrap();
        std::fs::copy(s.path(stem_of(&m.id).unwrap(), "data"), s.path(stem_of(&other.id).unwrap(), "data")).unwrap();
        assert_eq!(s.content(&other.id, T0).unwrap_err().status, StatusCode::NOT_FOUND);
        // nor with another key
        let stranger = Store { cipher: ChaCha20Poly1305::new_from_slice(&[8u8; 32]).unwrap(), ..s.clone() };
        assert!(stranger.list(T0).is_empty() && stranger.content(&m.id, T0).is_err());
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn a70_api_files_end_and_are_deleted_with_their_content() {
        let s = store("life");
        let a = add(&s, "a.txt", b"aaa", T0).unwrap();
        let b = add(&s, "b.txt", b"bbb", T0 + 10).unwrap();
        s.seal(stem_of(&a.id).unwrap(), "text", b"read").unwrap();
        assert_eq!(s.list(T0 + 10).iter().map(|m| m.filename.as_str()).collect::<Vec<_>>(), ["b.txt", "a.txt"], "newest first");
        // at its end the file is not given any more, even before it leaves the disk
        assert!(s.find(&a.id, T0 + 3_599).is_ok());
        assert_eq!(s.find(&a.id, T0 + 3_600).unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(s.list(T0 + 3_600).len(), 1);
        s.purge(T0 + 3_600);
        let stem = stem_of(&b.id).unwrap();
        assert_eq!(names(&s), [format!("{stem}.data"), format!("{stem}.meta")]);
        s.delete(&b.id, T0 + 20).unwrap();
        assert!(names(&s).is_empty(), "{:?}", names(&s));
        assert_eq!(s.delete(&b.id, T0 + 20).unwrap_err().status, StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn a70_api_files_have_a_limit_of_number_and_of_bytes() {
        let s = store("limit");
        for i in 0..3 {
            add(&s, "a.txt", b"x", T0 + i).unwrap();
        }
        assert!(add(&s, "a.txt", b"x", T0 + 3).unwrap_err().msg.contains("already 3 files"));
        // the ones whose time is over make room
        add(&s, "a.txt", b"x", T0 + 3_601).unwrap();
        assert_eq!(names(&s).len(), 4, "two files are left");
        assert!(add(&s, "a.txt", &[b'x'; 4_000], T0 + 3_601).unwrap_err().msg.contains("limit of"));
        assert_eq!(names(&s).len(), 4, "a refused file leaves nothing");
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn a70_api_delete_all_takes_the_contents_and_what_does_not_open() {
        let s = store("clear");
        let a = add(&s, "a.txt", b"aaa", T0).unwrap();
        s.seal(stem_of(&a.id).unwrap(), "text", b"read").unwrap();
        let stranger = Store { cipher: ChaCha20Poly1305::new_from_slice(&[8u8; 32]).unwrap(), ..s.clone() };
        add(&stranger, "b.txt", b"bbb", T0).unwrap();
        assert_eq!((s.list(T0).len(), s.usage().0), (1, 2), "one of them does not open, and it still takes space");
        std::fs::write(s.dir.join("notes.data"), b"not ours").unwrap();
        s.clear().unwrap();
        assert_eq!(names(&s), ["notes.data"]);
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn a70_api_the_days_of_the_settings_have_a_range() {
        for d in [1, 30, 90] {
            assert!(check_days(d).is_ok() && clamp_days(d) == d, "{d}");
        }
        for (d, stored) in [(0, 30), (91, 90), (u32::MAX, 90)] {
            let e = check_days(d).unwrap_err();
            assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_api_file_days"));
            assert_eq!(clamp_days(d), stored);
        }
        assert_eq!(u64::from(MAX_KEEP_DAYS) * 86_400, *KEEP_SECS.end());
        let old: crate::config::Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(old.api_file_days, 30, "a settings file from before the setting");
    }

    #[test]
    fn a70_api_an_id_is_never_a_path() {
        assert_eq!(stem_of("file-0123456789abcdef01234567"), Some("0123456789abcdef01234567"));
        for id in ["", "file-", "0123456789abcdef01234567", "file-0123456789ABCDEF01234567", "file-../../../history/x", "file-0123456789abcdef0123456", "file-0123456789abcdef012345678", "file-..\\0123456789abcdef0123"] {
            assert_eq!(stem_of(id), None, "{id}");
        }
        assert!(stem_of(&openai::rand_id("file")).is_some(), "the ids made here are valid");
        assert_eq!(clean_name("../../a\r\nb.txt"), "ab.txt");
        assert_eq!(clean_name("/"), "file");
    }

    #[test]
    fn a70_api_kinds_come_from_the_content() {
        let k = |n: &str, d: &[u8]| kind_of(n, d).map_err(|e| e.status.as_u16());
        assert_eq!(k("a.txt", b"\x89PNG\r\n\x1a\nrest"), Ok(Kind::Png));
        assert_eq!(k("a.png", b"\xFF\xD8\xFF\xE0"), Ok(Kind::Jpeg));
        assert_eq!(k("a", b"RIFF\x04\0\0\0WAVEfmt "), Ok(Kind::Wav));
        assert_eq!(k("a", b"%PDF-1.7"), Ok(Kind::Pdf));
        assert_eq!(k("a", b"\0\xFFjunk%PDF-1.7"), Ok(Kind::Pdf));
        assert_eq!(k("notes.md", b"how a file that starts with %PDF- is read"), Ok(Kind::Text));
        assert_eq!(k("A.DOCX", b"PK\x03\x04\0"), Ok(Kind::Docx));
        assert_eq!(k("a.xlsx", b"PK\x03\x04\0"), Err(400));
        assert_eq!(k("a.mp3", b"ID3\x03\0\0"), Err(400));
        assert_eq!(k("a.txt", b""), Err(400));
        assert_eq!(k("a.txt", &vec![b'a'; attach::MAX_FILE_BYTES + 1]), Err(413));
        assert_eq!(k("a.txt", &vec![b'a'; attach::MAX_FILE_BYTES]), Ok(Kind::Text));
    }

    #[test]
    fn a70_api_the_fence_is_longer_than_the_ticks_inside() {
        assert_eq!(block("a.txt", None, "x"), "### File: a.txt\n```\nx\n```");
        assert_eq!(block("a.md", Some("notes"), "```\nend\n````"), "### File: a.md\nnotes\n`````\n```\nend\n````\n`````");
    }

    #[test]
    fn a70_api_parts_that_cite_a_file() {
        let c = |p: Value, d: Door| cited(&p, d);
        assert!(c(json!({ "type": "text", "text": "x" }), Door::Chat).unwrap().is_none());
        assert!(c(json!({ "type": "input_image", "image_url": "data:x" }), Door::Responses).unwrap().is_none());
        assert!(c(json!({ "type": "image", "source": { "type": "base64" } }), Door::Anthropic).unwrap().is_none());
        assert!(c(json!({ "text": "no type" }), Door::Anthropic).unwrap().is_none());
        assert_eq!(c(json!({ "type": "file", "file": { "file_id": "f" } }), Door::Chat).unwrap().unwrap().id.as_deref(), Some("f"));
        assert_eq!(c(json!({ "type": "document", "title": "T", "source": { "type": "file", "file_id": "f" } }), Door::Anthropic).unwrap().unwrap().want, Want::Document);
        for (p, d, word) in [
            (json!({ "type": "file" }), Door::Chat, "object `file`"),
            (json!({ "type": "file", "file": {} }), Door::Chat, "exactly one"),
            (json!({ "type": "file", "file": { "file_id": "f", "file_data": "eA==" } }), Door::Chat, "exactly one"),
            (json!({ "type": "file", "file": { "file_id": 3 } }), Door::Chat, "must be a string"),
            (json!({ "type": "input_file", "file_url": "https://x/y.pdf" }), Door::Responses, "does not fetch"),
            (json!({ "type": "input_image", "file_id": "f", "image_url": "data:x" }), Door::Responses, "not both"),
            (json!({ "type": "document", "source": { "type": "file" } }), Door::Anthropic, "exactly one"),
        ] {
            let e = c(p.clone(), d).unwrap_err();
            assert!(e.msg.contains(word), "{p}: {}", e.msg);
        }
        assert_eq!(decode("eA==").unwrap(), b"x");
        assert_eq!(decode("data:text/plain;base64,eA==").unwrap(), b"x");
        for d in ["", "eA=", "data:text/plain,x", "e*=="] {
            assert!(decode(d).is_err(), "{d}");
        }
    }

    #[test]
    fn a70_api_the_list_goes_by_pages() {
        let m = |i: u64, purpose: &str| Meta { id: format!("f{i}"), filename: "a".into(), bytes: 1, purpose: purpose.into(), kind: Kind::Text, created_ms: i, expires_at: 9 };
        let all = || vec![m(4, "vision"), m(3, "user_data"), m(2, "user_data"), m(1, "user_data")];
        let go = |q: &[(&str, &str)], anthropic: bool| {
            let q = q.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            page_of(all(), &q, anthropic).map(|(p, more)| (p.into_iter().map(|m| m.id).collect::<Vec<_>>().join(" "), more)).map_err(|e| e.status.as_u16())
        };
        assert_eq!(go(&[], false), Ok(("f4 f3 f2 f1".into(), false)));
        assert_eq!(go(&[("limit", "2")], false), Ok(("f4 f3".into(), true)));
        assert_eq!(go(&[("limit", "2"), ("after", "f3")], false), Ok(("f2 f1".into(), false)));
        assert_eq!(go(&[("order", "asc"), ("purpose", "user_data"), ("after", "f1")], false), Ok(("f2 f3".into(), false)));
        assert_eq!(go(&[("page", "f2")], true), Ok(("f1".into(), false)));
        assert_eq!(go(&[("after", "gone")], false), Err(404));
        for q in [("limit", "0"), ("limit", "x"), ("order", "up"), ("before", "f1")] {
            assert_eq!(go(&[q], false), Err(400), "{q:?}");
        }
        assert_eq!(go(&[("before_id", "f1")], true), Err(400));
    }

    #[test]
    fn a70_api_the_form_of_an_upload() {
        let form = |parts: &[(&str, &str)], anthropic: bool| {
            let mut b = String::new();
            for (n, v) in parts {
                let f = if *n == "file" { "; filename=\"a.txt\"" } else { "" };
                b += &format!("--B\r\nContent-Disposition: form-data; name=\"{n}\"{f}\r\n\r\n{v}\r\n");
            }
            b += "--B--\r\n";
            read_form(b.as_bytes(), "B", anthropic)
        };
        let f = form(&[("purpose", "user_data"), ("file", "hi"), ("expires_after[anchor]", "created_at"), ("expires_after[seconds]", "3600")], false).unwrap();
        assert_eq!((f.name.as_str(), f.purpose.as_str(), f.keep, f.data.as_slice()), ("a.txt", "user_data", Some(3600), &b"hi"[..]));
        let f = form(&[("file", "hi")], true).unwrap();
        assert_eq!((f.purpose.as_str(), f.keep), ("user_data", None));
        for (parts, word) in [
            (&[("file", "x")][..], "`purpose` is missing"),
            (&[("purpose", "user_data")][..], "`file` is missing"),
            (&[("file", "x"), ("purpose", "batch")][..], "`batch`"),
            (&[("file", "x"), ("file", "y"), ("purpose", "vision")][..], "twice"),
            (&[("file", "x"), ("purpose", "vision"), ("expires_in_seconds", "60")][..], "expires_in_seconds"),
            (&[("file", "x"), ("purpose", "vision"), ("expires_after[anchor]", "now")][..], "anchor"),
            (&[("file", "x"), ("purpose", "vision"), ("other", "1")][..], "`other`"),
        ] {
            let Err(e) = form(parts, false) else { panic!("accepted: {parts:?}") };
            assert!(e.msg.contains(word), "{word}: {}", e.msg);
        }
    }
}
