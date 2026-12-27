//! Find photos by a text description (ROADMAP 26): the user points at a folder, every PNG/JPEG gets one CLIP vector, a
//! description gets another, and the pictures are listed from the closest to the farthest with their scores. There is NO
//! relevance cut (D227 showed one does not work yet): the list is a ranking, not a claim that the first entry matches.
//!
//! Untrusted pictures are decoded in the image child process (`v1_images`). The index (one, encrypted with the history key)
//! holds names, sizes, dates and vectors, never the pictures. Owner's computer only (`lan.rs`: `/api/photos*` is Manage).

pub mod model;
pub mod probe;

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        Arc, Mutex,
    },
};

use axum::{
    extract::State,
    http::{header, StatusCode},
    response::Response,
    routing::{get, post},
    Json, Router,
};
use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    download::PartSpec,
    errcode::coded,
    image::{FitRule, VisionCaps},
    search::walk::{self, Kind},
    server::Shared,
    v1_images::{to_chat_image, RawImage},
};

/// Planted defects (tests only): 1..10 the model and preprocessing, 11 the OCR mark is lost, 12 pictures walked without being
/// asked, 13 ranking upside down, 14 the thumbnail serves any file name.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A26_CLIP").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

pub const MODEL_ID: &str = "clip-vit-b32-laion";
pub const MODEL_NAME: &str = "CLIP ViT-B/32 (LAION-2B)";
pub const MODEL_LICENSE: &str = "MIT";
pub const MODEL_LICENSE_URL: &str = "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K";
/// Size and SHA-256 from the Hub API (read 2026-12-19). The tokenizer files are the OpenAI CLIP vocabulary as pinned by the
/// image models already in the catalog (the LAION repository stores them outside LFS, without a SHA-256).
pub const FILES: [(&str, &str, u64, &str); 3] = [
    (
        "model.safetensors",
        "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/1a25a446712ba5ee05982a381eed697ef9b435cf/model.safetensors",
        605_157_884,
        "74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff",
    ),
    (
        "vocab.json",
        "https://huggingface.co/IDKiro/sdxs-512-dreamshaper/resolve/76f720262bb051da75666b22c902a78c8e16c763/tokenizer/vocab.json",
        1_059_962,
        "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    ),
    (
        "merges.txt",
        "https://huggingface.co/IDKiro/sdxs-512-dreamshaper/resolve/76f720262bb051da75666b22c902a78c8e16c763/tokenizer/merges.txt",
        524_619,
        "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    ),
];
const MAX_PHOTOS: usize = 5_000;
const MAX_TOTAL: u64 = 4 * 1024 * 1024 * 1024;
const MAX_RESULTS: usize = 24;
pub(crate) const JOB_ID: &str = "clip:clip-vit-b32-laion";

pub(crate) fn model_dir(models: &Path) -> PathBuf {
    models.join("clip").join(MODEL_ID)
}

pub(crate) fn installed(models: &Path) -> bool {
    FILES.iter().all(|f| model_dir(models).join(f.0).is_file())
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Photo {
    pub rel: String,
    pub size: u64,
    pub mtime: u64,
    /// empty = the picture could not be read
    pub vector: Vec<f32>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Album {
    pub path: String,
    pub photos: Vec<Photo>,
}

impl Album {
    fn failed(&self) -> usize {
        self.photos.iter().filter(|p| p.vector.is_empty()).count()
    }
}

/// The pictures from the closest to the farthest: (name, score). Vectors are normalised, so the dot product is the cosine.
pub fn rank(album: &Album, query: &[f32], limit: usize) -> Vec<(String, f32)> {
    let mut out: Vec<(String, f32)> = album
        .photos
        .iter()
        .filter(|p| p.vector.len() == query.len())
        .map(|p| (p.rel.clone(), p.vector.iter().zip(query).map(|(a, b)| a * b).sum()))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if plant(13) {
        out.reverse();
    }
    out.truncate(limit);
    out
}

// ------------------------------------------------------------------ the file

const AAD: &[u8] = b"photos-album";

pub fn save(path: &Path, cipher: &ChaCha20Poly1305, album: &Album) -> Result<(), String> {
    let plain = serde_json::to_vec(album).map_err(|e| e.to_string())?;
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let sealed = cipher.encrypt(Nonce::from_slice(&nonce), Payload { msg: &plain, aad: AAD }).map_err(|_| coded("err_encrypt", &[], "failed to encrypt"))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    crate::fsafe::write_atomic(path, &[&nonce[..], &sealed].concat()).map_err(|e| e.to_string())
}

/// `None` when there is no album or it cannot be opened (it is then simply made again).
pub fn load(path: &Path, cipher: &ChaCha20Poly1305) -> Option<Album> {
    let data = std::fs::read(path).ok().filter(|d| d.len() > 28)?;
    let plain = cipher.decrypt(Nonce::from_slice(&data[..12]), Payload { msg: &data[12..], aad: AAD }).ok()?;
    serde_json::from_slice(&plain).ok()
}

fn album_path(st: &Shared) -> PathBuf {
    st.paths.home.join("photos").join("album.bin")
}

// ------------------------------------------------------------------ indexing

#[derive(Default)]
struct Job {
    running: AtomicBool,
    cancel: AtomicBool,
    done: AtomicUsize,
    total: AtomicUsize,
    error: Mutex<Option<String>>,
}

fn job() -> Arc<Job> {
    static JOB: std::sync::OnceLock<Arc<Job>> = std::sync::OnceLock::new();
    JOB.get_or_init(Default::default).clone()
}

/// Pictures of at most about a megapixel, decoded in the child process, aspect ratio kept.
pub(crate) fn decode(bytes: Vec<u8>) -> Result<(Vec<u8>, usize, usize), String> {
    let caps = VisionCaps { tile: 1, per_tile: 1, max_grid: 0, longest_edge: 0, fit: Some(FitRule { factor: 1, min_pixels: 1, max_pixels: 1_000_000 }) };
    let mut img = to_chat_image(&RawImage { msg: 0, data: bytes, overview_only: false }, caps)?;
    let (w, h) = img.size.ok_or("no picture")?;
    Ok((img.tiles.pop().ok_or("no picture")?, w, h))
}

fn excluded(st: &Shared) -> Vec<PathBuf> {
    [st.paths.home.clone(), st.paths.key_file(), st.paths.api_key_file()].into_iter().filter_map(|p| p.canonicalize().ok()).collect()
}

fn walk_photos(path: &str, exclude: &[PathBuf]) -> Result<walk::Walk, String> {
    // documents count towards the file limit too: the same walk as the document search
    let limits = walk::Limits { files: MAX_PHOTOS, total_bytes: MAX_TOTAL, ..walk::Limits::default() };
    let mut w = walk::walk_with(path, exclude, limits, true)?;
    w.files.retain(|f| f.kind == Kind::Image);
    if w.files.is_empty() {
        return Err(coded("err_photos_empty", &[], "No PNG or JPEG pictures were found there."));
    }
    Ok(w)
}

/// Vectors of every picture, reusing those of unchanged files of the same folder. A cancelled run keeps what it did.
fn build(found: &walk::Walk, path: &str, old: Option<&Album>, embed: &dyn Fn(Vec<u8>) -> Result<Vec<f32>, String>, job: &Job) -> Album {
    let old: std::collections::HashMap<&str, &Photo> =
        old.filter(|a| crate::search::store::same_path(&a.path, path)).map(|a| a.photos.iter().map(|p| (p.rel.as_str(), p)).collect()).unwrap_or_default();
    let mut album = Album { path: path.to_string(), photos: Vec::new() };
    job.total.store(found.files.len(), SeqCst);
    for f in &found.files {
        if job.cancel.load(SeqCst) {
            break;
        }
        let reuse = old.get(f.rel.as_str()).filter(|p| p.size == f.size && p.mtime == f.mtime && f.mtime != 0 && !p.vector.is_empty());
        let vector = match reuse {
            Some(p) => p.vector.clone(),
            None => walk::read_inside(&found.root, f).and_then(embed).unwrap_or_default(),
        };
        album.photos.push(Photo { rel: f.rel.clone(), size: f.size, mtime: f.mtime, vector });
        job.done.fetch_add(1, SeqCst);
    }
    album
}

// ------------------------------------------------------------------ routes

type ApiErr = (StatusCode, String);

fn err400(e: String) -> ApiErr {
    (StatusCode::BAD_REQUEST, e)
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, ApiErr> {
    tokio::task::spawn_blocking(f).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?.map_err(err400)
}

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/photos", get(state))
        .route("/photos/download", post(download))
        .route("/photos/delete-model", post(delete_model))
        .route("/photos/index", post(index).delete(forget))
        .route("/photos/cancel", post(cancel))
        .route("/photos/query", post(query))
        .route("/photos/thumb", post(thumb))
}

fn no_model() -> String {
    coded("err_photos_nomodel", &[], "The photo search model is not downloaded yet.")
}

fn no_album() -> String {
    coded("err_photos_noalbum", &[], "Choose a folder of photos first.")
}

fn failed(e: String) -> String {
    coded("err_photos_failed", &[&e], format!("The photo search failed: {e}"))
}

async fn state(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let (file, cipher) = (album_path(&st), st.history.cipher());
    let album = blocking(move || Ok(load(&file, &cipher))).await?;
    let j = job();
    let error = j.error.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Ok(Json(json!({
        "model": {
            "id": MODEL_ID, "name": MODEL_NAME, "license": MODEL_LICENSE, "license_url": MODEL_LICENSE_URL, "experimental": true,
            "size": FILES.iter().map(|f| f.2).sum::<u64>(), "installed": installed(&st.paths.models), "job": JOB_ID,
        },
        "album": album.map(|a| json!({ "path": a.path, "files": a.photos.len() - a.failed(), "failed": a.failed() })),
        "job": { "running": j.running.load(SeqCst), "done": j.done.load(SeqCst), "total": j.total.load(SeqCst), "error": error },
    })))
}

async fn download(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    start_download(&st).map_err(err400)?;
    Ok(Json(json!({ "job": JOB_ID })))
}

/// Starts the download of the model (every file SHA-256 checked); also used by the "Help us" battery.
pub(crate) fn start_download(st: &Shared) -> Result<(), String> {
    let dir = model_dir(&st.paths.models);
    if dir.exists() && !installed(&st.paths.models) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let base = crate::hf::test_origin().map(|u| u.origin().ascii_serialization());
    let files = FILES
        .iter()
        .map(|&(name, url, size, sha)| {
            let url = match (&base, url.strip_prefix(crate::hf::PUBLIC_BASE)) {
                (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
                _ => url.to_string(),
            };
            PartSpec { url, name: name.to_string(), size, sha256: sha.to_string() }
        })
        .collect();
    st.downloads.start_folder_root("clip", "clip", st.paths.clone(), JOB_ID.to_string(), MODEL_ID.to_string(), files, None)
}

async fn delete_model(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    if job().running.load(SeqCst) || st.downloads.list().iter().any(|p| p.id == JOB_ID && p.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let dir = model_dir(&st.paths.models);
    blocking(move || if dir.is_dir() { std::fs::remove_dir_all(&dir).map_err(|e| e.to_string()) } else { Ok(()) }).await?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
}

async fn index(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    if !installed(&st.paths.models) {
        return Err(err400(no_model()));
    }
    let path = b.path.trim().trim_matches('"').to_string();
    let exclude = excluded(&st);
    let p2 = path.clone();
    let found = blocking(move || walk_photos(&p2, &exclude)).await?;
    let j = job();
    if j.running.swap(true, SeqCst) {
        return Err((StatusCode::CONFLICT, coded("err_search_busy", &[], "Another index is being built. Wait for it or cancel it.")));
    }
    j.cancel.store(false, SeqCst);
    j.done.store(0, SeqCst);
    j.total.store(found.files.len(), SeqCst);
    *j.error.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let (dir, file, cipher) = (model_dir(&st.paths.models), album_path(&st), st.history.cipher());
    tokio::task::spawn_blocking(move || {
        let result = model::Clip::open(&dir).and_then(|clip| {
            let embed = |bytes: Vec<u8>| decode(bytes).and_then(|(rgb, w, h)| clip.picture(&rgb, w, h));
            let old = load(&file, &cipher);
            let album = build(&found, &path, old.as_ref(), &embed, &j);
            save(&file, &cipher, &album)
        });
        if let Err(e) = result {
            *j.error.lock().unwrap_or_else(|x| x.into_inner()) = Some(failed(e));
        }
        j.running.store(false, SeqCst);
    });
    Ok(Json(json!({ "ok": true })))
}

async fn cancel() -> Json<Value> {
    job().cancel.store(true, SeqCst);
    Json(json!({ "ok": true }))
}

async fn forget(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    if job().running.load(SeqCst) {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let file = album_path(&st);
    blocking(move || if file.is_file() { std::fs::remove_file(&file).map_err(|e| e.to_string()) } else { Ok(()) }).await?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct QueryBody {
    text: String,
}

async fn query(State(st): State<Shared>, Json(b): Json<QueryBody>) -> Result<Json<Value>, ApiErr> {
    let text: String = b.text.trim().chars().take(400).collect();
    if text.is_empty() {
        return Err(err400(coded("err_empty_messages", &[], "empty messages or a message with an invalid role")));
    }
    if !installed(&st.paths.models) {
        return Err(err400(no_model()));
    }
    let (dir, file, cipher) = (model_dir(&st.paths.models), album_path(&st), st.history.cipher());
    let out = blocking(move || {
        let album = load(&file, &cipher).ok_or_else(no_album)?;
        let q = model::Clip::open(&dir).and_then(|c| c.text(&text)).map_err(failed)?;
        let results: Vec<Value> = rank(&album, &q, MAX_RESULTS).into_iter().map(|(rel, score)| json!({ "file": rel, "score": (score as f64 * 1000.0).round() / 1000.0 })).collect();
        Ok(json!({ "results": results, "total": album.photos.len() - album.failed() }))
    })
    .await?;
    Ok(Json(out))
}

#[derive(Deserialize)]
struct ThumbBody {
    file: String,
}

/// The bytes of one picture of the album: only a name the album lists, and only inside its folder.
fn picture_of(album: &Album, rel: &str, exclude: &[PathBuf]) -> Result<(Vec<u8>, &'static str), String> {
    let missing = || coded("err_search_path", &[], "Choose the full path of an existing file or folder.");
    if !plant(14) && !album.photos.iter().any(|p| p.rel == rel) {
        return Err(missing());
    }
    let w = walk_photos(&album.path, exclude)?;
    let f = w.files.iter().find(|f| f.rel == rel).ok_or_else(missing)?;
    let bytes = walk::read_inside(&w.root, f)?;
    let mime = if bytes.starts_with(&[0xFF, 0xD8]) { "image/jpeg" } else { "image/png" };
    Ok((bytes, mime))
}

/// The photo search is ready: the model is installed and a folder was read (the check of a recipe before it runs).
pub(crate) fn ready(st: &Shared) -> Result<(), String> {
    if !installed(&st.paths.models) {
        return Err(no_model());
    }
    if !album_path(st).is_file() {
        return Err(no_album());
    }
    Ok(())
}

/// The files of the album that match `text`, the best first (the `find_photos` step of a recipe). Blocking. Only files that are still inside the folder.
pub(crate) fn find_files(st: &Shared, text: &str, limit: usize) -> Result<Vec<PathBuf>, String> {
    ready(st)?;
    let album = load(&album_path(st), &st.history.cipher()).ok_or_else(no_album)?;
    let q = model::Clip::open(&model_dir(&st.paths.models)).and_then(|c| c.text(text)).map_err(failed)?;
    let w = walk_photos(&album.path, &excluded(st))?;
    Ok(rank(&album, &q, usize::MAX).into_iter().filter_map(|(rel, _)| w.files.iter().find(|f| f.rel == rel).map(|f| f.path.clone())).take(limit).collect())
}

async fn thumb(State(st): State<Shared>, Json(b): Json<ThumbBody>) -> Result<Response, ApiErr> {
    let (file, cipher, exclude) = (album_path(&st), st.history.cipher(), excluded(&st));
    let (bytes, mime) = blocking(move || {
        let album = load(&file, &cipher).ok_or_else(no_album)?;
        picture_of(&album, &b.file, &exclude)
    })
    .await?;
    Response::builder()
        .header(header::CONTENT_TYPE, mime)
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(axum::body::Body::from(bytes))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

#[cfg(test)]
mod tests;
