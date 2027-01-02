//! Saved state of each conversation (ROADMAP 118, A28): the KV cache of the own engine after an answer is written to
//! `<data>/conv-state/<chat id>.kvs`, so that a long chat that is reopened (after a restart, an idle unload, another chat) continues
//! without computing its whole history again. On by default since A64 (`conv_state` in the settings).
//!
//! Rules:
//! - Only the web chat takes part: it sends the id of its conversation (`conv_id`). `/v1`, Ollama and autocomplete never do.
//! - The file is encrypted with the key of the conversation history (ChaCha20-Poly1305). Token ids and KV values never reach the
//!   disk in plain form; the only plain data are a magic, a version and two nonces and a length.
//! - A state is used only when the model file, context size, adapter set, engine version, CPU path and the switches that change
//!   values are the same, and only for the leading part whose TOKEN IDS equal those of the new prompt. A changed chat template,
//!   setting or edited message therefore reuses less or nothing; it cannot give other output.
//! - A device of the network uses `conv-state-remote` unless the owner shares the history (same rule as `lan::history_store`).
//! - The folders together are kept under `conv_state_max_mb` (oldest used first), deleting a chat deletes its state, and
//!   `DELETE /api/conv-state` removes all of them.
//! - The disk decides too (A64): together the files take at most a tenth of the free space (and never more than the setting), and nothing is
//!   written that would leave less than `DISK_RESERVE` free.
//! - A file is written `WRITE_WAIT` after the answer, so that several quick answers write once. It is written at once when the program closes
//!   (`write_now`) or when a conversation is about to be read back.
//! - Only plain KV sessions (f16 or the 8-bit `kv_type`) on the CPU without images or audio (the ones `prefix_kv_rows` supports).
//!   Qwen3.5, LFM, Gemma 4, DeepSeek-V4.1 and GPU sessions are simply computed as before. An 8-bit cache is written as its blocks,
//!   never converted, and a file of one type is not used by a session of the other (`Model::prefix_arch` names the type).
//!
//! Format (little endian): magic `BURITICS` | version u32 | header nonce (12) | header length u32 | header ciphertext |
//! body nonce (12) | body ciphertext. Header plain: key (32) | n_tokens u32 | n_tensors u32 | rows u64 each | token ids u32 each.
//! Body plain: positions 0..n_tokens of every KV tensor (K of every layer, then V).

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    future::Future,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use axum::{extract::State, http::HeaderMap, Json};
use chacha20poly1305::{
    aead::{Aead, AeadInPlace, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{native::model::Session, server::Shared};

const MAGIC: &[u8; 8] = b"BURITICS";
const FORMAT_VERSION: u32 = 1;
const EXT: &str = "kvs";
const DIR_OWNER: &str = "conv-state";
const DIR_REMOTE: &str = "conv-state-remote";
/// One state larger than this is never written.
const MAX_FILE_BYTES: u64 = 1 << 30;
const MAX_HEADER_BYTES: usize = 8 << 20;
/// Shorter conversations are recomputed in seconds: not worth a file.
const MIN_TOKENS: usize = 256;
/// A file is read only when it saves at least this many tokens over what is already in memory.
const MIN_GAIN: usize = 64;
/// Free disk space that a saved state never takes.
const DISK_RESERVE: u64 = 1 << 30;
/// How long a state waits in memory for a newer one of the same conversation before it is written.
const WRITE_WAIT: Duration = Duration::from_secs(20);
/// The longest wait for writes under way when the program closes or a conversation is read back.
pub(crate) const FINISH_WAIT: Duration = Duration::from_secs(20);

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A28_CONVSTATE=<n>`.
fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A28_CONVSTATE").ok().and_then(|v| v.parse::<u8>().ok()) == Some(n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

// ---------------------------------------------------------------- the request

/// What the server knows about a chat request whose state may be kept.
pub struct Ticket {
    /// folder of this request's history (owner or network)
    dir: PathBuf,
    /// both folders: the size limit covers them together
    all: [PathBuf; 2],
    id: String,
    cipher: ChaCha20Poly1305,
    max_bytes: u64,
    /// value of the "clear all" counter of `dir` when the request started
    epoch: u64,
    min_tokens: usize,
    min_gain: usize,
    wait: Duration,
}

impl Ticket {
    pub(crate) fn new(dirs: [PathBuf; 2], remote: bool, id: &str, cipher: ChaCha20Poly1305, max_bytes: u64) -> Option<Ticket> {
        if !valid_id(id) {
            return None;
        }
        let dir = dirs[usize::from(remote)].clone();
        let epoch = book().epochs.get(&dir).copied().unwrap_or(0);
        Some(Ticket { dir, all: dirs, id: id.to_string(), cipher, max_bytes, epoch, min_tokens: MIN_TOKENS, min_gain: MIN_GAIN, wait: WRITE_WAIT })
    }

    /// Small thresholds and no wait, for the tests with synthetic models.
    #[cfg(test)]
    pub(crate) fn thresholds(mut self, min_tokens: usize, min_gain: usize) -> Ticket {
        self.min_tokens = min_tokens;
        self.min_gain = min_gain;
        self.wait = Duration::ZERO;
        self
    }

    /// A long wait before the write, for the tests of the wait itself.
    #[cfg(test)]
    pub(crate) fn waiting(mut self, wait: Duration) -> Ticket {
        self.wait = wait;
        self
    }

    fn file(&self) -> PathBuf {
        self.dir.join(format!("{}.{EXT}", self.id))
    }
}

/// A ticket plus the identity of the loaded model, on the thread that computes the request.
pub struct Active {
    t: Arc<Ticket>,
    identity: String,
}

impl Active {
    pub(crate) fn new(t: Arc<Ticket>, identity: String) -> Active {
        Active { t, identity }
    }
}

tokio::task_local! {
    static TICKET: Option<Arc<Ticket>>;
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<Active>>> = const { RefCell::new(None) };
}

/// Runs the engine call with the ticket visible to the engine (same task).
pub async fn scope<F: Future>(t: Option<Arc<Ticket>>, f: F) -> F::Output {
    TICKET.scope(t, f).await
}

pub(crate) fn ticket_here() -> Option<Arc<Ticket>> {
    TICKET.try_with(|t| t.clone()).ok().flatten()
}

pub(crate) struct Entered(Option<Arc<Active>>);

impl Drop for Entered {
    fn drop(&mut self) {
        let previous = self.0.take();
        ACTIVE.with(|a| *a.borrow_mut() = previous);
    }
}

pub(crate) fn enter(active: Option<Arc<Active>>) -> Entered {
    Entered(ACTIVE.with(|a| std::mem::replace(&mut *a.borrow_mut(), active)))
}

pub(crate) fn current() -> Option<Arc<Active>> {
    ACTIVE.with(|a| a.borrow().clone())
}

fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn dirs(home: &Path) -> [PathBuf; 2] {
    [home.join(DIR_OWNER), home.join(DIR_REMOTE)]
}

/// Same rule as `lan::history_store`.
fn is_remote(from_network: bool, shared: bool) -> bool {
    from_network && !shared && !plant(5)
}

/// The ticket of a chat request, `None` when the feature is off or the request carries no conversation id.
pub(crate) async fn ticket(st: &Shared, headers: &HeaderMap, body: &Value) -> Option<Arc<Ticket>> {
    let id = body.get("conv_id").and_then(Value::as_str)?;
    let (on, max_mb) = {
        let s = st.settings.read().await;
        (s.conv_state, s.conv_state_max_mb)
    };
    if !on {
        return None;
    }
    let remote = is_remote(crate::lan::from_network(headers), crate::lan::share_history());
    Ticket::new(dirs(&st.paths.home), remote, id, st.history.cipher(), u64::from(max_mb) << 20).map(Arc::new)
}

/// Name, size and modification time of the model file (of every file of a model folder or of a split model). Contents are not read.
pub(crate) fn model_identity(path: &Path) -> Option<String> {
    fn one(p: &Path) -> Option<String> {
        let md = std::fs::metadata(p).ok()?;
        let t = md.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
        Some(format!("{}|{}|{t};", p.file_name()?.to_string_lossy(), md.len()))
    }
    let name = path.file_name()?.to_string_lossy().into_owned();
    let (folder, prefix) = if path.is_dir() {
        (path.to_path_buf(), String::new())
    } else if let Some(at) = name.find("-00001-of-") {
        (path.parent()?.to_path_buf(), name[..at + 1].to_string())
    } else {
        return one(path);
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_file() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(&prefix))).collect();
    files.sort();
    files.iter().map(|p| one(p)).collect()
}

/// Everything besides the token ids that decides the values of the KV cache.
fn state_key(identity: &str, arch: &str, ctx: usize, lora_key: u64) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut part = |p: &str| {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p.as_bytes());
    };
    part("buriti-convstate");
    part(env!("CARGO_PKG_VERSION"));
    part(if plant(2) { "" } else { identity });
    part(arch);
    part(&format!("ctx={ctx};lora={lora_key};{}", std::env::consts::ARCH));
    for v in ["BURITI_FLOAT_ACT", "BURITI_FORCE_GENERIC", "BURITI_ROPE_F64", "BURITI_ACT_GGML", "BURITI_NO_REPACK", "BURITI_NO_REPACK_Q6", "BURITI_NO_REPACK_IQ4NL", "BURITI_REPACK_IQ4NL", "BURITI_NEON_MODE", "BURITI_HRM_INT_ACT", "BURITI_TQ_ACT8"] {
        part(&std::env::var(v).unwrap_or_default());
    }
    #[cfg(target_arch = "x86_64")]
    part(&format!("avx2={};f16c={}", is_x86_feature_detected!("avx2"), is_x86_feature_detected!("f16c")));
    h.finalize().into()
}

// ---------------------------------------------------------------- the writer's bookkeeping

struct Book {
    seq: u64,
    /// newest save asked for each file: an older one that has not been written yet is dropped
    latest: BTreeMap<PathBuf, u64>,
    /// "clear all" counter per folder
    epochs: BTreeMap<PathBuf, u64>,
    /// files of deleted conversations: never written again
    dead: BTreeSet<PathBuf>,
    /// saves not finished per folder
    pending: BTreeMap<PathBuf, usize>,
    /// saves up to this number do not wait any longer
    hurry: u64,
}

static BOOK: Mutex<Book> = Mutex::new(Book { seq: 0, latest: BTreeMap::new(), epochs: BTreeMap::new(), dead: BTreeSet::new(), pending: BTreeMap::new(), hurry: 0 });
static DONE: Condvar = Condvar::new();
/// Held while a file is written or while a whole folder is cleared.
static DISK: Mutex<()> = Mutex::new(());

fn book() -> MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

fn disk() -> MutexGuard<'static, ()> {
    DISK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Removes the state of a deleted conversation. It does not wait for a write under way (this runs on the server's thread): the
/// writer looks at `dead` again after it renames its file and removes it.
pub(crate) fn forget(home: &Path, remote: bool, id: &str) {
    if !valid_id(id) {
        return;
    }
    let file = dirs(home)[usize::from(remote)].join(format!("{id}.{EXT}"));
    book().dead.insert(file.clone());
    DONE.notify_all();
    if !plant(4) {
        let _ = std::fs::remove_file(file);
    }
}

/// `forget` for a request (the same folder rule as the history).
pub(crate) fn forget_for(st: &Shared, headers: &HeaderMap, id: &str) {
    forget(&st.paths.home, is_remote(crate::lan::from_network(headers), crate::lan::share_history()), id);
}

fn state_files(dir: &Path) -> Vec<(std::time::SystemTime, u64, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    rd.flatten()
        .filter_map(|e| {
            let p = e.path();
            let md = e.metadata().ok()?;
            (md.is_file() && p.extension().is_some_and(|x| x == EXT)).then(|| (md.modified().unwrap_or(std::time::UNIX_EPOCH), md.len(), p))
        })
        .collect()
}

/// Removes leftovers of an interrupted write (`<id>.kvs.tmp<pid>`). Call with `DISK` held.
fn remove_temporaries(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        if e.file_name().to_string_lossy().contains(".kvs.tmp") {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Removes every state of one folder; returns how many files went.
pub(crate) fn clear(dir: &Path) -> usize {
    let _d = disk();
    *book().epochs.entry(dir.to_path_buf()).or_insert(0) += 1;
    remove_temporaries(dir);
    state_files(dir).into_iter().filter(|(_, _, p)| std::fs::remove_file(p).is_ok()).count()
}

/// (files, bytes) of one folder.
pub(crate) fn stats(dir: &Path) -> (usize, u64) {
    let f = state_files(dir);
    (f.len(), f.iter().map(|x| x.1).sum())
}

/// Deletes the least recently used states until both folders together are within `limit`. Never deletes `keep`.
fn prune(all: &[PathBuf], keep: &Path, limit: u64) {
    if plant(6) {
        return;
    }
    let mut files = Vec::new();
    for d in all {
        remove_temporaries(d);
        files.extend(state_files(d));
    }
    files.sort_by_key(|f| f.0);
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    for (_, len, p) in files {
        if total <= limit {
            break;
        }
        if p != keep && std::fs::remove_file(&p).is_ok() {
            total -= len;
        }
    }
}

/// What the files may take together: the setting, or a tenth of the space that would be free without them when that is less.
fn allowed(setting: u64, used: u64, free: Option<u64>) -> u64 {
    free.map_or(setting, |f| setting.min(f.saturating_add(used) / 10))
}

/// Whether a new file fits: the old one of the same conversation is still there while it is written.
fn room_for(size: u64, free: Option<u64>) -> bool {
    plant(9) || free.is_none_or(|f| f >= size.saturating_add(DISK_RESERVE))
}

// ---------------------------------------------------------------- save

/// The bytes to write, copied from the session in one short step.
pub(crate) struct Snapshot {
    key: [u8; 32],
    tokens: Vec<u32>,
    rows: Vec<usize>,
    data: Vec<u8>,
}

fn header_len(tensors: usize, tokens: usize) -> usize {
    32 + 4 + 4 + tensors * 8 + tokens * 4
}

/// Copies the state of a session after an answer; `None` when it is not worth keeping or not supported.
pub(crate) fn snapshot(a: &Active, sess: &Session, lora_key: u64, arch: &str) -> Option<Snapshot> {
    let n = sess.tokens.len();
    if n < a.t.min_tokens || n > sess.ctx() || sess.cache_owner != 1 || sess.img_key != 0 || !sess.spans.is_empty() || sess.lora_key != lora_key {
        return None;
    }
    let rows = sess.prefix_kv_rows()?;
    let size = rows.iter().map(|&r| r as u64 * n as u64 * 2).sum::<u64>() + (header_len(rows.len(), n) + 64) as u64;
    if size > MAX_FILE_BYTES.min(a.t.max_bytes) {
        eprintln!("[native] conversation state not saved: {} MiB is over the size limit", size >> 20);
        return None;
    }
    // the copy is held in memory until it is on disk: not on a machine that is short of it
    if size > 64 << 20 {
        if crate::embeddings::measure_ram().1.is_some_and(|free_mb| free_mb < (size >> 20) * 2 + 512) {
            eprintln!("[native] conversation state not saved: not enough free memory");
            return None;
        }
    }
    let data = sess.prefix_kv_export(&rows, n);
    Some(Snapshot { key: state_key(&a.identity, arch, sess.ctx(), lora_key), tokens: sess.tokens.clone(), rows, data })
}

fn aad(part: &str, id: &str, extra: &[u8]) -> Vec<u8> {
    let mut a = format!("buriti-convstate\0{part}\0{id}\0").into_bytes();
    a.extend_from_slice(extra);
    a
}

fn nonce() -> Result<[u8; 12], String> {
    let mut n = [0u8; 12];
    getrandom::fill(&mut n).map_err(|e| e.to_string())?;
    Ok(n)
}

fn encrypt_failed(_: chacha20poly1305::aead::Error) -> String {
    "failed to encrypt".to_string()
}

/// Encrypts and writes a snapshot (temporary file, then rename).
fn write_file(t: &Ticket, s: Snapshot) -> Result<u64, String> {
    let mut head = Vec::with_capacity(header_len(s.rows.len(), s.tokens.len()));
    head.extend_from_slice(&s.key);
    head.extend_from_slice(&(s.tokens.len() as u32).to_le_bytes());
    head.extend_from_slice(&(s.rows.len() as u32).to_le_bytes());
    for r in &s.rows {
        head.extend_from_slice(&(*r as u64).to_le_bytes());
    }
    for tk in &s.tokens {
        head.extend_from_slice(&tk.to_le_bytes());
    }
    let (nh, nb) = (nonce()?, nonce()?);
    let mut body = s.data;
    let head_ct = if plant(3) {
        head
    } else {
        let ct = t.cipher.encrypt(Nonce::from_slice(&nh), Payload { msg: &head, aad: &aad("head", &t.id, &[]) }).map_err(encrypt_failed)?;
        body.reserve_exact(16);
        t.cipher.encrypt_in_place(Nonce::from_slice(&nb), &aad("body", &t.id, &nh), &mut body).map_err(encrypt_failed)?;
        ct
    };
    std::fs::create_dir_all(&t.dir).map_err(|e| e.to_string())?;
    let tmp = t.dir.join(format!("{}.{EXT}.tmp{}", t.id, std::process::id()));
    let put = |path: &Path| -> std::io::Result<()> {
        let mut f = std::fs::File::create(path)?;
        f.write_all(MAGIC)?;
        f.write_all(&FORMAT_VERSION.to_le_bytes())?;
        f.write_all(&nh)?;
        f.write_all(&(head_ct.len() as u32).to_le_bytes())?;
        f.write_all(&head_ct)?;
        f.write_all(&nb)?;
        f.write_all(&body)
    };
    let size = (8 + 4 + 12 + 4 + head_ct.len() + 12 + body.len()) as u64;
    if let Err(e) = put(&tmp).and_then(|_| std::fs::rename(&tmp, t.file())) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    Ok(size)
}

/// Writes a snapshot when the disk has room for it, and removes the oldest files over the limit.
fn store(t: &Ticket, file: &Path, s: Snapshot) -> Result<(), String> {
    std::fs::create_dir_all(&t.dir).map_err(|e| e.to_string())?;
    let free = crate::download::quantize_job::free_disk_space(&t.dir);
    let limit = allowed(t.max_bytes, t.all.iter().map(|d| stats(d).1).sum(), free);
    let size = (s.data.len() + header_len(s.rows.len(), s.tokens.len()) + 100) as u64;
    if size > limit || !room_for(size, free) {
        return Err(format!("{} MiB do not fit in the free disk space", size.div_ceil(1 << 20)));
    }
    write_file(t, s)?;
    // the chat may have been deleted while the file was being written
    let gone = book().dead.contains(file);
    if gone {
        let _ = std::fs::remove_file(file);
    } else {
        prune(&t.all, file, limit);
    }
    Ok(())
}

/// Waits until this save is due: its time is over, somebody is in a hurry, or a newer state (or a deletion) made it useless.
fn wait_turn(t: &Ticket, file: &Path, seq: u64) {
    let until = Instant::now() + t.wait;
    let mut b = book();
    while b.hurry < seq && b.latest.get(file) == Some(&seq) && !b.dead.contains(file) {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        b = DONE.wait_timeout(b, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Writes at once every state that is waiting and returns when they are on disk, or after `max`.
pub(crate) fn write_now(max: Duration) {
    let until = Instant::now() + max;
    let mut b = book();
    if !plant(10) {
        b.hurry = b.seq;
    }
    DONE.notify_all();
    while b.pending.values().any(|n| *n > 0) {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        b = DONE.wait_timeout(b, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Writes the snapshot on a thread of its own, after `WRITE_WAIT`: the answer is not held back and the session lock is free.
pub(crate) fn save_later(a: &Active, s: Snapshot) {
    let t = a.t.clone();
    let file = t.file();
    let seq = {
        let mut b = book();
        b.seq += 1;
        let seq = b.seq;
        b.latest.insert(file.clone(), seq);
        *b.pending.entry(t.dir.clone()).or_insert(0) += 1;
        seq
    };
    DONE.notify_all(); // an older state of this conversation that is still waiting gives up now
    let dir = t.dir.clone();
    let spawned = std::thread::Builder::new().name("buriti-convstate".into()).spawn(move || {
        wait_turn(&t, &file, seq);
        {
            let _d = disk();
            let wanted = {
                let b = book();
                let w = b.latest.get(&file) == Some(&seq) && !b.dead.contains(&file) && (plant(8) || b.epochs.get(&t.dir).copied().unwrap_or(0) == t.epoch);
                w
            };
            if wanted {
                if let Err(e) = store(&t, &file, s) {
                    eprintln!("[native] conversation state not saved: {e}");
                }
            }
        }
        finished(&t.dir);
    });
    if spawned.is_err() {
        finished(&dir);
    }
}

fn finished(dir: &Path) {
    if let Some(n) = book().pending.get_mut(dir) {
        *n = n.saturating_sub(1);
    }
    DONE.notify_all();
}

/// Waits until every save of this folder has ended (tests).
#[cfg(test)]
pub(crate) fn flush(dir: &Path) {
    let mut b = book();
    while b.pending.get(dir).copied().unwrap_or(0) > 0 {
        b = DONE.wait(b).unwrap_or_else(|e| e.into_inner());
    }
}

// ---------------------------------------------------------------- restore

/// Reads the file of this conversation and puts into `sess` the leading positions whose tokens `prompt` shares. Returns how many
/// (0 = the session is untouched: no file, another model or setting, damaged file, or nothing to gain).
pub(crate) fn restore(a: &Active, sess: &mut Session, prompt: &[u32], lora_key: u64, arch: &str) -> usize {
    match try_restore(a, sess, prompt, lora_key, arch) {
        Ok(n) => n,
        Err(why) => {
            eprintln!("[native] saved conversation state not used: {why}");
            0
        }
    }
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn try_restore(a: &Active, sess: &mut Session, prompt: &[u32], lora_key: u64, arch: &str) -> Result<usize, &'static str> {
    let t = &a.t;
    let Some(rows) = sess.prefix_kv_rows() else { return Ok(0) };
    let have = if sess.cache_owner == 1 && sess.lora_key == lora_key { common(&sess.tokens, prompt) } else { 0 };
    if prompt.len() < t.min_tokens || have + t.min_gain >= prompt.len() {
        return Ok(0);
    }
    // this conversation may still be waiting to be written
    let waiting = {
        let b = book();
        b.pending.get(&t.dir).copied().unwrap_or(0) > 0 && b.latest.contains_key(&t.file())
    };
    if waiting && !plant(11) {
        write_now(FINISH_WAIT);
    }
    let Ok(mut f) = std::fs::File::open(t.file()) else { return Ok(0) };
    let len = f.metadata().map_err(|_| "cannot read the file")?.len();
    if len > MAX_FILE_BYTES {
        return Err("file too large");
    }
    let mut fixed = [0u8; 8 + 4 + 12 + 4];
    f.read_exact(&mut fixed).map_err(|_| "truncated file")?;
    if &fixed[..8] != MAGIC || fixed[8..12] != FORMAT_VERSION.to_le_bytes() {
        return Err("not a state file of this version");
    }
    let nh: [u8; 12] = fixed[12..24].try_into().map_err(|_| "truncated file")?;
    let hlen = u32::from_le_bytes(fixed[24..28].try_into().map_err(|_| "truncated file")?) as usize;
    if hlen > MAX_HEADER_BYTES {
        return Err("header too large");
    }
    let mut head_ct = vec![0u8; hlen];
    f.read_exact(&mut head_ct).map_err(|_| "truncated file")?;
    let head = t.cipher.decrypt(Nonce::from_slice(&nh), Payload { msg: &head_ct, aad: &aad("head", &t.id, &[]) }).map_err(|_| "could not decrypt")?;
    if head.len() < 40 || head[..32] != state_key(&a.identity, arch, sess.ctx(), lora_key) {
        return Ok(0); // another model, context size, adapter set, version or CPU path: simply computed again
    }
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    let (n_saved, n_tensors) = (word(32) as usize, word(36) as usize);
    if n_tensors != rows.len() || n_saved > sess.ctx() || head.len() != header_len(n_tensors, n_saved) {
        return Err("layout mismatch");
    }
    for (i, &r) in rows.iter().enumerate() {
        let at = 40 + i * 8;
        if head[at..at + 8] != (r as u64).to_le_bytes() {
            return Err("layout mismatch");
        }
    }
    let saved: Vec<u32> = (0..n_saved).map(|i| word(40 + n_tensors * 8 + i * 4)).collect();
    let shared = if plant(1) { n_saved } else { common(&saved, prompt) };
    let n = shared.min(n_saved).min(prompt.len().saturating_sub(1));
    if n < have + t.min_gain {
        return Ok(0);
    }
    let mut nb = [0u8; 12];
    f.read_exact(&mut nb).map_err(|_| "truncated file")?;
    let mut body = Vec::with_capacity((len as usize).saturating_sub(fixed.len() + hlen + nb.len()));
    f.read_to_end(&mut body).map_err(|_| "cannot read the file")?;
    drop(f);
    t.cipher.decrypt_in_place(Nonce::from_slice(&nb), &aad("body", &t.id, &nh), &mut body).map_err(|_| "could not decrypt")?;
    if body.len() != rows.iter().map(|r| r * n_saved * 2).sum::<usize>() {
        return Err("data length mismatch");
    }
    // keep positions 0..n of every tensor, moved to the front of the same buffer
    if !plant(7) {
        let (mut from, mut to) = (0usize, 0usize);
        for &r in &rows {
            body.copy_within(from..from + r * n * 2, to);
            from += r * n_saved * 2;
            to += r * n * 2;
        }
    }
    body.truncate(rows.iter().map(|r| r * n * 2).sum());
    if !sess.prefix_kv_import(&rows, n, &body) {
        return Err("layout does not fit this session");
    }
    sess.tokens = prompt[..n].to_vec();
    sess.img_key = 0;
    sess.spans.clear();
    sess.cache_owner = 1;
    sess.lora_key = lora_key;
    // the file was used: it is the last one the size limit removes
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(t.file()) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
    Ok(n)
}

// ---------------------------------------------------------------- routes

pub(crate) fn routes() -> axum::Router<Shared> {
    axum::Router::new().route("/conv-state", axum::routing::get(status).delete(clear_all))
}

/// The folders a request may see: its own; the owner's computer sees (and clears) both.
fn visible(st: &Shared, headers: &HeaderMap) -> Vec<PathBuf> {
    let all = dirs(&st.paths.home);
    if !crate::lan::from_network(headers) {
        all.to_vec()
    } else {
        vec![all[usize::from(is_remote(true, crate::lan::share_history()))].clone()]
    }
}

async fn status(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let (files, bytes) = visible(&st, &headers).iter().map(|d| stats(d)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    Json(json!({ "files": files, "bytes": bytes }))
}

async fn clear_all(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let folders = visible(&st, &headers);
    let removed = tokio::task::spawn_blocking(move || folders.iter().map(|d| clear(d)).sum::<usize>()).await.unwrap_or(0);
    Json(json!({ "removed": removed }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("buriti-convstate-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn put(path: &Path, bytes: usize, age_secs: u64) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, vec![0u8; bytes]).unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(age_secs)).unwrap();
    }

    #[test]
    fn the_limit_covers_both_folders_and_removes_the_least_recently_used() {
        let h = home("prune");
        let [own, remote] = dirs(&h);
        put(&own.join("a.kvs"), 100, 300);
        put(&remote.join("b.kvs"), 100, 200);
        put(&own.join("c.kvs"), 100, 100);
        put(&own.join("c.kvs.tmp99"), 100, 0);
        put(&own.join("notes.txt"), 5000, 900);
        prune(&[own.clone(), remote.clone()], &own.join("c.kvs"), 250);
        assert!(!own.join("a.kvs").exists(), "the oldest goes first");
        assert!(remote.join("b.kvs").exists() && own.join("c.kvs").exists());
        assert!(!own.join("c.kvs.tmp99").exists(), "leftovers of a write are removed");
        assert!(own.join("notes.txt").exists(), "other files are never touched");
        prune(&[own.clone(), remote.clone()], &own.join("c.kvs"), 10);
        assert!(own.join("c.kvs").exists() && !remote.join("b.kvs").exists(), "the file just written stays");
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn a_full_disk_gets_fewer_files_or_none() {
        const G: u64 = 1 << 30;
        assert_eq!(allowed(2 * G, 0, Some(200 * G)), 2 * G, "plenty of space: the setting decides");
        assert_eq!(allowed(2 * G, 0, Some(10 * G)), G, "a tenth of what is free");
        assert_eq!(allowed(2 * G, G, Some(9 * G)), G, "the files that are there count as free space, or the limit would shrink at every save");
        assert_eq!(allowed(2 * G, 0, Some(0)), 0);
        assert_eq!(allowed(2 * G, 0, None), 2 * G, "an unknown disk: only the setting");
        assert!(room_for(100, Some(G + 100)));
        assert!(!room_for(100, Some(G + 99)), "the last gigabyte is never taken");
        assert!(room_for(100, None));
    }

    fn waiting(h: &Path, id: &str) -> Active {
        let c = <ChaCha20Poly1305 as chacha20poly1305::aead::KeyInit>::new_from_slice(&[7u8; 32]).unwrap();
        let t = Ticket::new(dirs(h), false, id, c, 1 << 30).unwrap().waiting(Duration::from_secs(600));
        Active::new(Arc::new(t), "m".into())
    }

    fn small(bytes: usize) -> Snapshot {
        Snapshot { key: [0; 32], tokens: vec![1, 2, 3], rows: vec![2], data: vec![5u8; bytes] }
    }

    #[test]
    fn several_quick_answers_write_only_the_newest_state_and_closing_writes_it_at_once() {
        let h = home("wait");
        let a = waiting(&h, "00000000000000a1");
        save_later(&a, small(1000));
        save_later(&a, small(5000));
        let start = Instant::now();
        write_now(Duration::from_secs(30));
        assert!(start.elapsed() < Duration::from_secs(25), "closing does not wait for the turn");
        let (files, bytes) = stats(&dirs(&h)[0]);
        assert_eq!(files, 1);
        assert!(bytes > 5000 && bytes < 5400, "the newest state is the one on disk: {bytes}");
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn a_deleted_conversation_that_was_waiting_is_never_written() {
        let h = home("waitdel");
        let id = "00000000000000a2";
        let a = waiting(&h, id);
        save_later(&a, small(1000));
        forget(&h, false, id);
        write_now(Duration::from_secs(30));
        assert_eq!(stats(&dirs(&h)[0]).0, 0);
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn delete_and_clear_remove_only_what_they_should() {
        let h = home("forget");
        let [own, remote] = dirs(&h);
        let id = "0123456789abcdef";
        put(&own.join(format!("{id}.kvs")), 10, 0);
        put(&remote.join(format!("{id}.kvs")), 10, 0);
        forget(&h, true, "../../../etc/passwd");
        forget(&h, true, id);
        assert!(own.join(format!("{id}.kvs")).exists(), "a device of the network never deletes the owner's state");
        assert!(!remote.join(format!("{id}.kvs")).exists(), "deleting the chat deletes its state");
        assert_eq!(stats(&own), (1, 10));
        assert_eq!(clear(&own), 1);
        assert_eq!(stats(&own), (0, 0));
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn a_network_device_uses_its_own_folder_unless_the_history_is_shared() {
        assert!(!is_remote(false, false));
        assert!(!is_remote(false, true));
        assert!(is_remote(true, false), "a device of the network must not reach the owner's states");
        assert!(!is_remote(true, true));
        let c = <ChaCha20Poly1305 as chacha20poly1305::aead::KeyInit>::new_from_slice(&[7u8; 32]).unwrap();
        let h = PathBuf::from("h");
        assert_eq!(Ticket::new(dirs(&h), true, "0123456789abcdef", c.clone(), 1).unwrap().dir, h.join(DIR_REMOTE));
        assert!(Ticket::new(dirs(&h), false, "../x", c.clone(), 1).is_none());
        assert!(Ticket::new(dirs(&h), false, "0123456789ABCDEF", c, 1).is_none());
    }

    #[test]
    fn the_identity_follows_every_file_of_the_model() {
        let h = home("identity");
        let shard1 = h.join("m-00001-of-00002.gguf");
        std::fs::write(&shard1, b"a").unwrap();
        std::fs::write(h.join("m-00002-of-00002.gguf"), b"b").unwrap();
        let before = model_identity(&shard1).unwrap();
        std::fs::write(h.join("m-00002-of-00002.gguf"), b"bb").unwrap();
        assert_ne!(model_identity(&shard1).unwrap(), before, "another shard changed");
        let folder = model_identity(&h).unwrap();
        std::fs::write(h.join("config.json"), b"{}").unwrap();
        assert_ne!(model_identity(&h).unwrap(), folder);
        assert!(model_identity(&h.join("missing.gguf")).is_none());
        assert_ne!(state_key("a", "x", 1, 0), state_key("b", "x", 1, 0));
        assert_ne!(state_key("a", "x", 1, 0), state_key("a", "y", 1, 0));
        assert_ne!(state_key("a", "x", 1, 0), state_key("a", "x", 2, 0));
        assert_ne!(state_key("a", "x", 1, 0), state_key("a", "x", 1, 5));
        let _ = std::fs::remove_dir_all(&h);
    }
}
