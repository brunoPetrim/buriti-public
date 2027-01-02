//! The fixed chat prefix on disk (D272). Some templates write a long fixed text before every chat (GigaChat 3.1: 1,091 tokens, 374 s to
//! compute on the development machine). `warm.rs` computes it in the background after every load; this module keeps the KV cache
//! of those positions in `<data>/prefix-cache/<key>.kvp`, so a restart or an idle unload reads the file instead of computing again.
//!
//! The file holds only the template's own text (the prefix is the common part of two chats with different dummy user messages), never
//! user text. It is plain data: it is read with checked lengths and a SHA-256, never executed. Anything that does not match (key,
//! token ids, layout, checksum, size) is ignored and the session is left untouched.
//!
//! Format (little endian): magic `BURITIKV` | version u32 | key (64 ASCII hex) | n_tokens u64 | n_tensors u32 | n_tensors x u64 byte
//! length | n_tokens x u32 token id | the raw bytes of positions 0..n_tokens of every tensor (K of every layer, then V) | SHA-256 of
//! everything before it.
//!
//! Supported: CPU, f16 KV, no recurrent state, no sliding buffer, no images. Everything else is `Skipped`.

use super::*;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"BURITIKV";
const FORMAT_VERSION: u32 = 1;
const EXT: &str = "kvp";
/// A prefix whose file would be larger than this is not saved.
pub(super) const MAX_FILE_BYTES: u64 = 512 << 20;
/// The folder is kept under this size by deleting the oldest `.kvp` files after a save.
pub(super) const MAX_DIR_BYTES: u64 = 2 << 30;
const FIXED_HEAD: usize = 8 + 4 + 64 + 8 + 4;

#[cfg(test)]
thread_local! {
    /// Only for the tests with teeth (per thread): 1 = `decode` skips the checksum, 2 = the snapshot corrupts its last byte before the
    /// checksum is computed, 3 = `decode` does not compare the token ids.
    pub(super) static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[inline]
fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        PLANT.with(|c| c.get() == n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

/// Where the cache goes and which file the model is: what `native::start` knows.
pub(super) struct PrefixSite {
    pub model_file: PathBuf,
    pub dir: PathBuf,
}

pub(super) fn disabled() -> bool {
    std::env::var_os("BURITI_NO_PREFIX_CACHE").is_some()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// File name, size and modification time of the model file (the whole file is NOT read).
pub(super) fn model_identity(path: &Path) -> Option<String> {
    let md = std::fs::metadata(path).ok()?;
    let secs = md.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    Some(format!("{}|{}|{}", path.file_name()?.to_string_lossy(), md.len(), secs))
}

/// The diagnostic switches and the CPU path that change the values of the cache (same bits are only promised for the same path).
fn compute_path() -> String {
    let mut s = String::new();
    for v in ["BURITI_FLOAT_ACT", "BURITI_FORCE_GENERIC", "BURITI_ROPE_F64", "BURITI_ACT_GGML", "BURITI_NO_REPACK", "BURITI_NO_REPACK_Q6", "BURITI_NEON_MODE", "BURITI_HRM_INT_ACT", "BURITI_TQ_ACT8"] {
        s.push_str(&format!("{v}={};", std::env::var(v).unwrap_or_default()));
    }
    s.push_str(std::env::consts::ARCH);
    #[cfg(target_arch = "x86_64")]
    {
        s.push_str(&format!(";avx2={};f16c={}", is_x86_feature_detected!("avx2"), is_x86_feature_detected!("f16c")));
    }
    s
}

/// The key (64 hex characters) of one prefix: format version, model file, session context, adapter set, architecture (with
/// the KV type, `Model::prefix_arch`), compute path and the token ids.
pub(super) fn make_key(identity: &str, ctx: usize, lora_key: u64, arch: &str, tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(b"buriti-kvp\0");
    h.update(FORMAT_VERSION.to_le_bytes());
    for part in [identity, arch, &compute_path()] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.update((ctx as u64).to_le_bytes());
    h.update(lora_key.to_le_bytes());
    h.update((tokens.len() as u64).to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    hex(&h.finalize())
}

fn valid_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

fn file_of(dir: &Path, key: &str) -> Result<PathBuf, String> {
    if !valid_key(key) {
        return Err("invalid prefix cache key".into());
    }
    Ok(dir.join(format!("{key}.{EXT}")))
}

/// Builds the file bytes. `lens[i]` is the byte length of tensor `i`; `data` is their concatenation.
pub(super) fn encode(key: &str, tokens: &[u32], lens: &[u64], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(FIXED_HEAD + lens.len() * 8 + tokens.len() * 4 + data.len() + 32);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    out.extend_from_slice(&(lens.len() as u32).to_le_bytes());
    for l in lens {
        out.extend_from_slice(&l.to_le_bytes());
    }
    for t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(data);
    let sum = Sha256::digest(&out);
    out.extend_from_slice(&sum);
    out
}

/// Checks a whole file against what is expected NOW and returns the data part. Any difference is an `Err` with the reason.
pub(super) fn decode<'a>(file: &'a [u8], key: &str, tokens: &[u32], lens: &[u64]) -> Result<&'a [u8], &'static str> {
    if file.len() < FIXED_HEAD + 32 {
        return Err("file too short");
    }
    let (body, sum) = file.split_at(file.len() - 32);
    if !plant(1) && Sha256::digest(body)[..] != *sum {
        return Err("checksum mismatch");
    }
    let mut pos = 0usize;
    let mut take = |n: usize| -> Option<&'a [u8]> {
        let end = pos.checked_add(n)?;
        let s = body.get(pos..end)?;
        pos = end;
        Some(s)
    };
    if take(8).ok_or("truncated")? != MAGIC {
        return Err("bad magic");
    }
    if u32::from_le_bytes(take(4).ok_or("truncated")?.try_into().unwrap()) != FORMAT_VERSION {
        return Err("other format version");
    }
    if take(64).ok_or("truncated")? != key.as_bytes() {
        return Err("key mismatch");
    }
    let n_tokens = u64::from_le_bytes(take(8).ok_or("truncated")?.try_into().unwrap());
    let n_tensors = u32::from_le_bytes(take(4).ok_or("truncated")?.try_into().unwrap()) as usize;
    if n_tokens != tokens.len() as u64 || n_tensors != lens.len() {
        return Err("layout mismatch");
    }
    for want in lens {
        if u64::from_le_bytes(take(8).ok_or("truncated")?.try_into().unwrap()) != *want {
            return Err("tensor size mismatch");
        }
    }
    let ids = take(tokens.len().checked_mul(4).ok_or("truncated")?).ok_or("truncated")?;
    if !plant(3) && !ids.chunks_exact(4).zip(tokens).all(|(c, t)| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == *t) {
        return Err("token ids differ");
    }
    let total = lens.iter().try_fold(0u64, |a, l| a.checked_add(*l)).ok_or("size overflow")?;
    let data = &body[pos..];
    if data.len() as u64 != total {
        return Err("data length mismatch");
    }
    Ok(data)
}

fn write_atomic(dir: &Path, key: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    let target = file_of(dir, key)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create the prefix cache folder: {e}"))?;
    let tmp = dir.join(format!("{key}.{EXT}.tmp{}", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write the prefix cache file: {e}"));
    }
    if let Err(e) = std::fs::rename(&tmp, &target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot move the prefix cache file into place: {e}"));
    }
    Ok(target)
}

/// Deletes the oldest `*.kvp` files until the folder is within `limit` bytes. Never touches `keep` or any other kind of file.
pub(super) fn prune(dir: &Path, keep: &Path, limit: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some(EXT) {
            continue;
        }
        let Ok(md) = e.metadata() else { continue };
        if md.is_file() {
            files.push((md.modified().unwrap_or(std::time::UNIX_EPOCH), md.len(), p));
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort_by_key(|f| f.0);
    for (_, len, p) in files {
        if total <= limit {
            break;
        }
        if p == keep {
            continue;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= len;
        }
    }
}

/// What `snapshot`/`write_snapshot` found.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Save {
    Written(u64),
    Skipped(&'static str),
}

/// What a load did.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Restore {
    Restored(usize),
    Skipped(String),
}

/// The bytes to write, copied from a session in one short step (call it with the session lock held, write the file after releasing it).
pub(super) struct Snapshot {
    tokens: Vec<u32>,
    lens: Vec<u64>,
    data: Vec<u8>,
}

pub(super) fn snapshot(sess: &Session, n_tokens: usize) -> Result<Snapshot, &'static str> {
    let Some(rows) = sess.prefix_kv_rows() else { return Err("session not supported (recurrent, sliding or no cache)") };
    if sess.cache_owner != 1 {
        return Err("cache not written by the CPU");
    }
    if sess.img_key != 0 || !sess.spans.is_empty() {
        return Err("session holds images");
    }
    if n_tokens == 0 || sess.tokens.len() < n_tokens || n_tokens > sess.ctx() {
        return Err("prefix not in the session");
    }
    let lens: Vec<u64> = rows.iter().map(|r| (*r as u64) * (n_tokens as u64) * 2).collect();
    let size = lens.iter().sum::<u64>() + (FIXED_HEAD + lens.len() * 8 + n_tokens * 4 + 32) as u64;
    if size > MAX_FILE_BYTES {
        return Err("prefix file would be too large");
    }
    let mut data = sess.prefix_kv_export(&rows, n_tokens);
    if plant(2) {
        if let Some(b) = data.last_mut() {
            *b ^= 0xFF; // planted: the file is valid (checksummed) but the last value is wrong
        }
    }
    Ok(Snapshot { tokens: sess.tokens[..n_tokens].to_vec(), lens, data })
}

/// Writes the snapshot (atomically) and prunes the folder.
pub(super) fn write_snapshot(dir: &Path, key: &str, s: &Snapshot) -> Result<Save, String> {
    let bytes = encode(key, &s.tokens, &s.lens, &s.data);
    let path = write_atomic(dir, key, &bytes)?;
    prune(dir, &path, MAX_DIR_BYTES);
    Ok(Save::Written(bytes.len() as u64))
}

/// `snapshot` + `write_snapshot` in one call (tests and callers that do not need to release a lock in between).
pub(super) fn save(sess: &Session, n_tokens: usize, key: &str, dir: &Path) -> Result<Save, String> {
    match snapshot(sess, n_tokens) {
        Ok(s) => write_snapshot(dir, key, &s),
        Err(why) => Ok(Save::Skipped(why)),
    }
}

/// The layout a load needs; `None` when this session cannot take a restored prefix (not empty, or not a supported session).
pub(super) fn plan(sess: &Session) -> Option<Vec<usize>> {
    if !sess.tokens.is_empty() || sess.img_key != 0 || !sess.spans.is_empty() {
        return None;
    }
    sess.prefix_kv_rows()
}

/// Reads and verifies the file for `prefix` (no session involved, no lock needed). `Ok(None)` = there is no file.
pub(super) fn read_verified(dir: &Path, key: &str, prefix: &[u32], rows: &[usize]) -> Result<Option<Vec<u8>>, String> {
    let path = file_of(dir, key)?;
    let md = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read the prefix cache file: {e}")),
    };
    if md.len() > MAX_FILE_BYTES {
        return Err("prefix cache file too large".into());
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read the prefix cache file: {e}"))?;
    let lens: Vec<u64> = rows.iter().map(|r| (*r as u64) * (prefix.len() as u64) * 2).collect();
    let data = decode(&bytes, key, prefix, &lens).map_err(|w| w.to_string())?;
    Ok(Some(data.to_vec()))
}

/// Copies verified data into an EMPTY session (the only step that touches it). `lora_key` is the adapter set the key was made for.
pub(super) fn apply(sess: &mut Session, rows: &[usize], prefix: &[u32], data: &[u8], lora_key: u64) -> Restore {
    if plan(sess).as_deref() != Some(rows) {
        return Restore::Skipped("the session changed since the plan".into());
    }
    if !sess.prefix_kv_import(rows, prefix.len(), data) {
        return Restore::Skipped("layout does not fit this session".into());
    }
    sess.tokens = prefix.to_vec();
    sess.img_key = 0;
    sess.cache_owner = 1;
    sess.lora_key = lora_key;
    Restore::Restored(prefix.len())
}

/// Restores `prefix` from `<dir>/<key>.kvp` into `sess`. A missing, foreign, damaged or truncated file gives `Skipped` and leaves
/// the session exactly as it was.
pub(super) fn load(sess: &mut Session, key: &str, prefix: &[u32], dir: &Path, lora_key: u64) -> Restore {
    let Some(rows) = plan(sess) else { return Restore::Skipped("session not empty or not supported".into()) };
    match read_verified(dir, key, prefix, &rows) {
        Ok(Some(data)) => apply(sess, &rows, prefix, &data, lora_key),
        Ok(None) => Restore::Skipped("no file".into()),
        Err(why) => Restore::Skipped(why),
    }
}
