//! The stage service: the HELPER side of a model split between computers by pipeline (ROADMAP item 77, round a23).
//!
//! A paired device (the owner's other computer, paired with the PIN like any browser, D222/D230/D233) can ask this computer to run the
//! layers `[lo, hi)` of a model that THIS computer already has on disk. Only hidden vectors and token ids cross the network; model
//! weights never do. The routes live under `/api/stage/*`, behind the same network gate as the rest of `/api` (a paired token, the
//! `Host` check, revocation, the PIN): this module adds nothing to who may come in, it adds what a paired device may do:
//!
//! - `GET  /api/stage/info`    free memory, threads and the catalog models this computer has (JSON);
//! - `POST /api/stage/open`    JSON `{model, sha256, lo, hi, ctx, q8}` -> loads ONLY that layer range with `Stage::load` and answers
//!   `{session, lo, hi, n_layer, n_embd, n_vocab, ctx, memory_mb, first, last, idle_secs}`;
//! - `POST /api/stage/forward` query `session`, `start`, `seq`, `logits` (0|1), `kind` (`tokens`|`hidden`), raw body = token ids (u32 LE)
//!   or an `encode_hidden` batch; answers raw bytes and the header `x-stage-out` = `hidden` (an `encode_hidden` batch), `logits`
//!   (`encode_hidden(1, n_vocab, logits)`) or `done` (empty);
//! - `POST /api/stage/close`   JSON `{session}` (optional: without it every session of the calling device is closed).
//!
//! Rules (each one has a test and a planted bug, `BURITI_PLANT_A23_STAGESVC=n`):
//! 1. The model is named by catalog id and its SHA-256; the id must be a catalog entry whose hash equals the one sent AND the file on
//!    disk must hash to it (computed once per file and process, then remembered by path, size and time). A different file never runs.
//! 2. One session per paired device, `MAX_SESSIONS_TOTAL` per computer; a device that is revoked, or the network access being switched
//!    off, drops its sessions at once. A session nobody calls for `IDLE_SECS` is dropped (its memory comes back); the next call gets 410.
//! 3. Memory: the stage's weights, its KV cache for `ctx` and the buffers (the formula of `pipeplan.rs`, checked equal in a test) must
//!    fit the usable RAM (`fit::usable_ram_mb`) minus what the other stage sessions already hold, or the open is refused with the numbers.
//! 4. Bodies are capped (per call at most `MAX_CALL_TOKENS` tokens; the route cap `MAX_BODY` is a second wall).
//! 5. `forward` is IDEMPOTENT per `seq`: every call carries `seq = previous + 1`; a call with the SAME `seq` as the last one executed
//!    returns the stored answer (header `x-stage-replayed: 1`) without running again, so the owner can retry a call whose answer was
//!    lost (timeout, cut connection) without the KV cache seeing the batch twice; any other `seq` is refused (409). `start` may not
//!    leave a gap (`start <= positions written`); a smaller `start` rewrites from there and the later positions are forgotten.
//! 6. The session belongs to the device that opened it: another paired device gets "gone", not "forbidden" (no way to probe ids).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Query, State},
    http::{header, HeaderMap, HeaderName, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    errcode::{coded, coded_owned},
    native::{
        gguf::{Gguf, Value as GValue},
        model::{
            stage::{decode_hidden, encode_hidden, Stage, StageIn, StageOut, WIRE_HEADER},
            Session,
        },
    },
    pipeplan::{LayerCost, ModelCost},
    server::Shared,
};

type ApiErr = (StatusCode, String);

/// A session nobody calls for this long is dropped.
pub const IDLE_SECS: u64 = 900;
/// Stage sessions on this computer at once (one per paired device inside it).
pub const MAX_SESSIONS_TOTAL: usize = 4;
/// Tokens in one `forward` call (a prefill chunk is 32; this leaves room for the other side to choose).
pub const MAX_CALL_TOKENS: usize = 256;
/// The route wall of `forward`: no body may be bigger than this, whatever the model (`MAX_CALL_TOKENS * n_embd * 4` of a 16384-wide model is 16 MiB).
pub const MAX_BODY: usize = 32 << 20;
const OPEN_BODY: usize = 4096;
/// Name of the request header the network gate fills with the id of the paired device (any value from outside is removed there).
pub const DEVICE_HEADER: &str = "x-buriti-device";

/// Test-only planted defects (`BURITI_PLANT_A23_STAGESVC=<n>`), to prove the checks have teeth. Always false in the program.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_STAGESVC").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// The clock of the idle timeout. Tests move it forward (never back) instead of sleeping for minutes.
#[cfg(test)]
pub(crate) static SKEW_SECS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tests: pretend this computer has this many MB of RAM (0 = the real number). Own knob, so other tests that set the global one are not disturbed.
#[cfg(test)]
pub(crate) static RAM_MB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total and available RAM in MB of this computer (the knob above in tests).
pub fn ram() -> (u64, Option<u64>) {
    #[cfg(test)]
    {
        let t = RAM_MB.load(std::sync::atomic::Ordering::SeqCst);
        if t > 0 {
            return (t, Some(t / 4 * 3));
        }
    }
    crate::embeddings::measure_ram()
}

/// Tests: how many of the next successful `forward` answers are replaced by a 502 (the work is done, the answer is lost).
#[cfg(test)]
pub(crate) static DROP_REPLIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests: how many times the layers ran for a session (a replayed call does not count).
#[cfg(test)]
pub(crate) fn runs_of(session: &str) -> Option<u64> {
    let e = svc().iter().find(|e| e.id == session).cloned()?;
    let n = e.inner.try_lock().ok().map(|g| g.runs);
    n
}

fn now() -> Instant {
    let base = Instant::now();
    #[cfg(test)]
    let base = base + Duration::from_secs(SKEW_SECS.load(std::sync::atomic::Ordering::SeqCst));
    base
}

// ------------------------------------------------------------------------------------------------ errors

fn bad(why: impl AsRef<str>) -> ApiErr {
    (StatusCode::BAD_REQUEST, coded_owned("err_stage_bad", vec![why.as_ref().to_string()], format!("The stage request is not valid: {}", why.as_ref())))
}

fn gone() -> ApiErr {
    (StatusCode::GONE, coded("err_stage_gone", &[], "This stage session is closed or expired. Open it again."))
}

fn seq_err(got: u64, want: u64) -> ApiErr {
    (StatusCode::CONFLICT, coded_owned("err_stage_seq", vec![got.to_string(), want.to_string()], format!("The stage call is out of order (got number {got}, expected {want}).")))
}

// ------------------------------------------------------------------------------------------------ sessions

/// The state that changes with every call, behind one async lock: one call per session at a time.
struct Inner {
    session: Session,
    /// positions whose KV is written, `0..pos`
    pos: usize,
    /// number of the last call that ran (the next one must be `seq + 1`)
    seq: u64,
    /// its answer: (`x-stage-out`, body), kept so the same call can be repeated without running
    reply: Option<(&'static str, Vec<u8>)>,
    /// how many times the layers really ran (a replay does not count)
    runs: u64,
}

struct Entry {
    id: String,
    device: String,
    stage: Stage,
    lo: usize,
    hi: usize,
    ctx: usize,
    n_embd: usize,
    n_vocab: usize,
    first: bool,
    mem_mb: f64,
    last_used: Mutex<Instant>,
    inner: Arc<tokio::sync::Mutex<Inner>>,
}

static SVC: Mutex<Vec<Arc<Entry>>> = Mutex::new(Vec::new());

fn svc() -> std::sync::MutexGuard<'static, Vec<Arc<Entry>>> {
    SVC.lock().unwrap_or_else(|e| e.into_inner())
}

/// The paired device of a request: the id the gate wrote, or `local` for the owner's own computer (no gate).
pub fn device_of(headers: &HeaderMap) -> String {
    headers.get(DEVICE_HEADER).and_then(|h| h.to_str().ok()).filter(|s| !s.is_empty() && s.len() <= 64).unwrap_or("local").to_string()
}

/// Drops the sessions that were idle too long and those of devices that are no longer paired.
pub fn purge() {
    let devices: Vec<String> = svc().iter().map(|e| e.device.clone()).collect();
    let dead: Vec<String> = devices.into_iter().filter(|d| d != "local" && !crate::lan::device_alive(d)).collect();
    let t = now();
    let idle = Duration::from_secs(IDLE_SECS);
    svc().retain(|e| {
        let used = *e.last_used.lock().unwrap_or_else(|x| x.into_inner());
        let expired = !plant(4) && t.saturating_duration_since(used) > idle;
        !(expired || dead.contains(&e.device))
    });
}

/// Every session of one paired device (revoked).
pub fn drop_device(id: &str) -> usize {
    let mut v = svc();
    let n = v.len();
    v.retain(|e| e.device != id);
    n - v.len()
}

/// Every session (the network access was switched off, or every device was disconnected).
pub fn drop_all() -> usize {
    let mut v = svc();
    let n = v.len();
    v.clear();
    n
}

/// Number of open stage sessions (status screens and tests).
pub fn open_count() -> usize {
    svc().len()
}

fn find(device: &str, id: &str) -> Result<Arc<Entry>, ApiErr> {
    purge();
    let hit = svc().iter().find(|e| e.id == id && (e.device == device || plant(6))).cloned();
    let e = hit.ok_or_else(gone)?;
    *e.last_used.lock().unwrap_or_else(|x| x.into_inner()) = now();
    Ok(e)
}

// ------------------------------------------------------------------------------------------------ the cost of a model file

fn tensor_bytes(info: &crate::native::gguf::TensorInfo) -> u64 {
    let Some(dt) = Gguf::dtype_of(info) else { return 0 };
    let (be, bb) = dt.block();
    let elems: u64 = info.dims.iter().map(|&d| d as u64).product();
    elems / be as u64 * bb as u64
}

fn meta_u64(g: &Gguf, key: &str) -> Option<u64> {
    g.meta.get(key).and_then(GValue::as_u64)
}

/// What a stage of this model costs, read from the header of the file only (nothing is mapped into memory).
/// Plain dense models only (the architectures a stage can run); the KV is f16.
pub fn model_cost(g: &Gguf) -> Result<ModelCost, String> {
    let arch = g.meta.get("general.architecture").and_then(GValue::as_str).ok_or("the file has no architecture")?.to_string();
    let n_layer = meta_u64(g, &format!("{arch}.block_count")).ok_or("the file has no layer count")? as usize;
    let n_embd = meta_u64(g, &format!("{arch}.embedding_length")).ok_or("the file has no embedding width")?;
    let n_head = meta_u64(g, &format!("{arch}.attention.head_count")).filter(|n| *n > 0).ok_or("the file has no head count")?;
    let n_kv = meta_u64(g, &format!("{arch}.attention.head_count_kv")).unwrap_or(n_head);
    let head_dim = meta_u64(g, &format!("{arch}.attention.key_length")).unwrap_or(n_embd / n_head);
    if n_layer == 0 || n_layer > 4096 || n_embd == 0 || n_embd > u32::MAX as u64 {
        return Err("the file has an impossible layer count or width".into());
    }
    let mut layers: Vec<LayerCost> = (0..n_layer).map(|_| LayerCost { weight_bytes: 0, kv_bytes_per_token: 2 * n_kv * head_dim * 2, state_bytes: 0 }).collect();
    let (mut embed, mut head, mut norm) = (0u64, 0u64, 0u64);
    for (name, info) in &g.tensors {
        let b = tensor_bytes(info);
        if let Some(rest) = name.strip_prefix("blk.") {
            let Some(i) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok()).filter(|i| *i < n_layer) else { continue };
            layers[i].weight_bytes += b;
        } else if name == "token_embd.weight" {
            embed = b;
        } else if name == "output.weight" {
            head = b;
        } else if name == "output_norm.weight" {
            norm = b;
        }
    }
    // a file that ties the head to the embedding has no `output.weight`: the last stage loads its own copy of the embedding
    if head == 0 {
        head = embed;
    }
    Ok(ModelCost { layers, embed_bytes: embed, head_bytes: head + norm, n_embd: n_embd as u32 })
}

/// Memory of the stage `[lo, hi)` in MiB: the formula of `pipeplan.rs` (a test keeps the two equal).
pub fn stage_memory_mb(m: &ModelCost, lo: usize, hi: usize, ctx: u32) -> f64 {
    let mut b: u64 = m.layers[lo..hi].iter().map(|l| l.weight_bytes + l.kv_bytes_per_token * ctx as u64 + l.state_bytes).sum();
    if lo == 0 {
        b += m.embed_bytes;
    }
    if hi == m.layers.len() {
        b += m.head_bytes;
    }
    b += (crate::fit::OWN_BASE_MB * 1_048_576.0) as u64 + 2 * m.n_embd as u64 * 4 * 512;
    b as f64 / 1_048_576.0
}

// ------------------------------------------------------------------------------------------------ the model file and its hash

type HashKey = (PathBuf, u64, u64);

fn hash_cache() -> &'static Mutex<HashMap<HashKey, String>> {
    static C: OnceLock<Mutex<HashMap<HashKey, String>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// SHA-256 of a file (hex). Remembered by path, size and modification time for the life of the process: a 5 GB file is read once.
pub fn file_sha256(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    let key = (path.to_path_buf(), meta.len(), mtime);
    if let Some(h) = hash_cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(h.clone());
    }
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    hash_cache().lock().unwrap_or_else(|e| e.into_inner()).insert(key, hex.clone());
    Ok(hex)
}

#[cfg(test)]
static TEST_MODELS: Mutex<Vec<(String, PathBuf, String)>> = Mutex::new(Vec::new());

/// Tests: a model that is not in the catalog (id, file, the hash the catalog would carry).
#[cfg(test)]
pub(crate) fn register_test_model(id: &str, path: PathBuf, sha256: &str) {
    let mut v = TEST_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    v.retain(|(i, _, _)| i != id);
    v.push((id.to_string(), path, sha256.to_string()));
}

/// Tests: (name, file, sha256, size) of a registered test model, for the owner side (`machines_api`).
#[cfg(test)]
pub(crate) fn test_model_info(id: &str) -> Option<(String, PathBuf, String, u64)> {
    let v = TEST_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    let (i, p, s) = v.iter().find(|(i, _, _)| i == id)?;
    Some((format!("test model {i}"), p.clone(), s.clone(), std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)))
}

/// The file of a catalog model on THIS computer, and the SHA-256 the catalog says it has. The hash the caller sent must be equal to the
/// catalog's; the file itself is hashed later (`verify_model`).
pub fn resolve_model(models_dir: &Path, id: &str, sha: &str) -> Result<(PathBuf, String), ApiErr> {
    let missing = |what: &str| (StatusCode::NOT_FOUND, coded_owned("err_stage_model", vec![id.to_string()], format!("This computer does not have the model '{id}' ({what}). Download it here first.")));
    let (path, want) = {
        #[cfg(test)]
        let t = TEST_MODELS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(i, _, _)| i == id).map(|(_, p, s)| (p.clone(), s.clone()));
        #[cfg(not(test))]
        let t: Option<(PathBuf, String)> = None;
        match t {
            Some(x) => x,
            None => {
                let e = crate::catalog::CATALOG.iter().find(|e| e.id == id).ok_or_else(|| missing("not in the catalog"))?;
                let p = models_dir.join(e.file);
                match std::fs::metadata(&p) {
                    Ok(m) if m.is_file() && m.len() == e.size => {}
                    _ => return Err(missing("file missing or of another size")),
                }
                (p, e.sha256.to_string())
            }
        }
    };
    if !plant(1) && !sha.trim().eq_ignore_ascii_case(&want) {
        return Err((StatusCode::CONFLICT, coded_owned("err_stage_sha", vec![id.to_string()], format!("The model '{id}' on this computer is not the same file (SHA-256 differs from the one sent)."))));
    }
    if !path.is_file() {
        return Err(missing("file missing"));
    }
    Ok((path, want))
}

/// The file on disk has the hash the catalog states (a download is verified when it is made; a file that was swapped or damaged
/// since is caught here, once per process).
pub fn verify_model(path: &Path, want: &str) -> Result<(), ApiErr> {
    if plant(9) {
        return Ok(());
    }
    let got = file_sha256(path).map_err(|e| bad(format!("cannot read the model file: {e}")))?;
    if !got.eq_ignore_ascii_case(want) {
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        return Err((StatusCode::CONFLICT, coded_owned("err_stage_sha", vec![name.clone()], format!("The model file '{name}' on this computer does not match its SHA-256 (damaged or changed)."))));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ routes

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/stage/info", get(info))
        .route("/stage/open", post(open).layer(DefaultBodyLimit::max(OPEN_BODY)))
        .route("/stage/forward", post(forward).layer(DefaultBodyLimit::max(MAX_BODY)))
        .route("/stage/close", post(close).layer(DefaultBodyLimit::max(OPEN_BODY)))
}

async fn info(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    purge();
    let (total, avail) = ram();
    let dir = st.paths.models.clone();
    let models: Vec<Value> = crate::catalog::CATALOG
        .iter()
        .filter(|e| e.native && !e.embedding && std::fs::metadata(dir.join(e.file)).map(|m| m.is_file() && m.len() == e.size).unwrap_or(false))
        .map(|e| json!({ "id": e.id, "file": e.file, "sha256": e.sha256, "size": e.size }))
        .collect();
    let held: f64 = svc().iter().map(|e| e.mem_mb).sum();
    let mine = svc().iter().any(|e| e.device == device_of(&headers));
    Json(json!({
        "stage_api": 1,
        "ram_total_mb": total,
        "ram_free_mb": avail,
        "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "sessions": open_count(),
        "max_sessions": MAX_SESSIONS_TOTAL,
        "held_mb": held,
        "has_session": mine,
        "models": models,
    }))
}

#[derive(Deserialize)]
struct OpenReq {
    model: String,
    sha256: String,
    lo: usize,
    hi: usize,
    ctx: usize,
    #[serde(default)]
    q8: bool,
}

async fn open(State(st): State<Shared>, headers: HeaderMap, Json(req): Json<OpenReq>) -> Result<Json<Value>, ApiErr> {
    purge();
    let device = device_of(&headers);
    if req.model.len() > 128 || req.sha256.len() != 64 {
        return Err(bad("model id or SHA-256 has a wrong size"));
    }
    if req.ctx < 64 || req.ctx > (1 << 21) {
        return Err(bad("the context must be between 64 and 2097152 tokens"));
    }
    cap_check(&device)?;
    let (path, want) = resolve_model(&st.paths.models, &req.model, &req.sha256)?;
    let (ctx, lo, hi, q8) = (req.ctx, req.lo, req.hi, req.q8);
    let dev2 = device.clone();
    let entry = tokio::task::spawn_blocking(move || -> Result<Entry, ApiErr> {
        // 1. what it would cost, from the header only
        let header = Gguf::open_header(&path).map_err(|e| bad(format!("cannot read the model file: {}", crate::errcode::english(&e))))?;
        let cost = model_cost(&header).map_err(bad)?;
        drop(header);
        if lo >= hi || hi > cost.layers.len() {
            return Err(bad(format!("invalid layer range [{lo}, {hi}) for a model with {} layers", cost.layers.len())));
        }
        let need = stage_memory_mb(&cost, lo, hi, ctx as u32);
        let held: f64 = svc().iter().map(|e| e.mem_mb).sum();
        let (total, avail) = ram();
        let m = crate::fit::Machine { ram_total_mb: total, ram_available_mb: avail, gpu: None, reserved_mb: 0 };
        let usable = crate::fit::usable_ram_mb(&m) - held;
        if need > usable && !plant(7) {
            return Err((
                StatusCode::INSUFFICIENT_STORAGE,
                coded_owned("err_stage_memory", vec![format!("{need:.0}"), format!("{:.0}", usable.max(0.0))], format!("This computer cannot hold that part of the model: it needs about {need:.0} MB and has about {:.0} MB to spare.", usable.max(0.0))),
            ));
        }
        // 2. the file is the one the catalog states (read once per process)
        verify_model(&path, &want)?;
        // 3. load ONLY these layers
        let stage = Stage::load(&path, lo, hi, true).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, coded_owned("err_stage_load", vec![e.clone()], format!("This computer cannot run that part of the model: {e}"))))?;
        if ctx > stage.model().cfg.n_ctx_train {
            return Err(bad(format!("the context {ctx} is longer than the {} the model was trained for", stage.model().cfg.n_ctx_train)));
        }
        let session = stage.new_session(ctx, q8);
        let sp = stage.span();
        Ok(Entry {
            id: new_id(),
            device: dev2,
            lo,
            hi,
            ctx,
            n_embd: stage.n_embd(),
            n_vocab: stage.n_vocab(),
            first: sp.first,
            mem_mb: need,
            last_used: Mutex::new(now()),
            inner: Arc::new(tokio::sync::Mutex::new(Inner { session, pos: 0, seq: 0, reply: None, runs: 0 })),
            stage,
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("stage open: {e}")))??;
    let reply = json!({
        "session": entry.id, "lo": entry.lo, "hi": entry.hi, "n_layer": entry.stage.n_layer(), "n_embd": entry.n_embd, "n_vocab": entry.n_vocab,
        "ctx": entry.ctx, "memory_mb": entry.mem_mb, "first": entry.first, "last": entry.hi == entry.stage.n_layer(), "idle_secs": IDLE_SECS,
    });
    // the final check and the insert happen under ONE lock: two opens that raced cannot both get in
    {
        let mut v = svc();
        cap_check_in(&v, &device)?;
        v.push(Arc::new(entry));
    }
    start_sweeper();
    Ok(Json(reply))
}

fn cap_check(device: &str) -> Result<(), ApiErr> {
    cap_check_in(&svc(), device)
}

fn cap_check_in(v: &[Arc<Entry>], device: &str) -> Result<(), ApiErr> {
    if !plant(2) && v.iter().any(|e| e.device == device) {
        return Err((StatusCode::CONFLICT, coded("err_stage_cap", &[], "This device already has a stage session here. Close it first.")));
    }
    if !plant(8) && v.len() >= MAX_SESSIONS_TOTAL {
        return Err((StatusCode::CONFLICT, coded_owned("err_stage_total", vec![MAX_SESSIONS_TOTAL.to_string()], format!("This computer already helps with {MAX_SESSIONS_TOTAL} models. Try again later."))));
    }
    Ok(())
}

pub(crate) fn new_id() -> String {
    let mut raw = [0u8; 12];
    getrandom::fill(&mut raw).expect("randomness");
    raw.iter().map(|b| format!("{b:02x}")).collect()
}

/// A background task that drops idle sessions even when nobody calls (started once, by the first open).
fn start_sweeper() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Ok(h) = tokio::runtime::Handle::try_current() {
            h.spawn(async {
                loop {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    purge();
                }
            });
        }
    });
}

fn param<T: std::str::FromStr>(q: &HashMap<String, String>, key: &str) -> Result<T, ApiErr> {
    q.get(key).and_then(|v| v.trim().parse::<T>().ok()).ok_or_else(|| bad(format!("the parameter '{key}' is missing or not a number")))
}

fn hdr(name: &'static str) -> HeaderName {
    HeaderName::from_static(name)
}

fn answer(out: &'static str, body: Vec<u8>, replayed: bool) -> Response {
    let mut r = ([(header::CONTENT_TYPE, "application/octet-stream"), (hdr("x-stage-out"), out), (header::CACHE_CONTROL, "no-store")], body).into_response();
    if replayed {
        r.headers_mut().insert(hdr("x-stage-replayed"), header::HeaderValue::from_static("1"));
    }
    r
}

async fn forward(headers: HeaderMap, Query(q): Query<HashMap<String, String>>, body: Bytes) -> Result<Response, ApiErr> {
    let device = device_of(&headers);
    let sid = q.get("session").cloned().unwrap_or_default();
    let ent = find(&device, &sid)?;
    let start: usize = param(&q, "start")?;
    let seq: u64 = param(&q, "seq")?;
    let want_logits = q.get("logits").map(|v| v == "1").unwrap_or(false);
    let kind = q.get("kind").map(String::as_str).unwrap_or("");
    let limit = match kind {
        "tokens" => 4 * MAX_CALL_TOKENS,
        "hidden" => WIRE_HEADER + MAX_CALL_TOKENS * ent.n_embd * 4,
        _ => return Err(bad("the parameter 'kind' must be 'tokens' or 'hidden'")),
    };
    if body.len() > limit && !plant(3) {
        return Err((StatusCode::PAYLOAD_TOO_LARGE, coded_owned("err_stage_big", vec![body.len().to_string(), limit.to_string()], format!("The stage call is too big ({} bytes, at most {limit}).", body.len()))));
    }
    // one call at a time per session; everything below happens under this lock
    let guard = ent.inner.clone().lock_owned().await;
    *ent.last_used.lock().unwrap_or_else(|x| x.into_inner()) = now();
    if seq != 0 && seq == guard.seq && !plant(5) {
        if let Some((k, b)) = guard.reply.clone() {
            return Ok(answer(k, b, true));
        }
    }
    if seq != guard.seq + 1 {
        return Err(seq_err(seq, guard.seq + 1));
    }
    if start > guard.pos && !plant(10) {
        return Err((StatusCode::CONFLICT, coded_owned("err_stage_gap", vec![start.to_string(), guard.pos.to_string()], format!("The stage call starts at position {start} but only {} are written.", guard.pos))));
    }
    // the input
    let (tokens, hidden, n): (Vec<u32>, Vec<f32>, usize) = if kind == "tokens" {
        if body.is_empty() || body.len() % 4 != 0 {
            return Err(bad("the token list is empty or not made of 4-byte numbers"));
        }
        let t: Vec<u32> = body.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let n = t.len();
        (t, Vec::new(), n)
    } else {
        let (n, h) = decode_hidden(&body, ent.n_embd, MAX_CALL_TOKENS).map_err(bad)?;
        (Vec::new(), h, n)
    };
    let (n_embd, n_vocab) = (ent.n_embd, ent.n_vocab);
    let ent2 = ent.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut g = guard;
        let input = if tokens.is_empty() { StageIn::Hidden(&hidden) } else { StageIn::Tokens(&tokens) };
        let r = ent2.stage.forward(&mut g.session, input, start, want_logits);
        (g, r)
    })
    .await;
    let (mut g, r) = match joined {
        Ok(x) => x,
        Err(e) => {
            // a panic inside the engine: the session cannot be trusted any more
            svc().retain(|x| x.id != ent.id);
            return Err((StatusCode::INTERNAL_SERVER_ERROR, coded_owned("err_stage_failed", vec![e.to_string()], format!("The stage failed: {e}"))));
        }
    };
    let out = r.map_err(bad)?;
    let (kind_out, bytes): (&'static str, Vec<u8>) = match out {
        StageOut::Hidden(h) => ("hidden", encode_hidden(n, n_embd, &h).map_err(bad)?),
        StageOut::Logits(l) => ("logits", encode_hidden(1, n_vocab, &l).map_err(bad)?),
        StageOut::Done => ("done", Vec::new()),
    };
    g.pos = start + n;
    g.seq = seq;
    g.runs += 1;
    g.reply = Some((kind_out, bytes.clone()));
    #[cfg(test)]
    {
        // tests: the call ran and its state is kept, but the answer is lost on the way (a gateway error), so the client has to repeat it
        if DROP_REPLIES.fetch_update(std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst, |v| v.checked_sub(1)).is_ok() {
            return Err((StatusCode::BAD_GATEWAY, "reply dropped by the test".to_string()));
        }
    }
    Ok(answer(kind_out, bytes, false))
}

#[derive(Deserialize, Default)]
struct CloseReq {
    #[serde(default)]
    session: String,
}

async fn close(headers: HeaderMap, body: Bytes) -> Json<Value> {
    let device = device_of(&headers);
    let req: CloseReq = serde_json::from_slice(&body).unwrap_or_default();
    let mut v = svc();
    let before = v.len();
    v.retain(|e| !(e.device == device && (req.session.is_empty() || e.id == req.session)));
    Json(json!({ "closed": before - v.len() }))
}

#[cfg(test)]
#[path = "stage_service_tests.rs"]
pub(crate) mod tests;
