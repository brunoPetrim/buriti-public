//! HTTP routes of the MLX feature (task T6). The data routes (`GET /api/mlx/catalog`) and `remove` work on every platform; the
//! download is gated by `hfmodel::gate` (`err_mlx_platform` on a system that cannot run MLX models).
//!
//! * `GET  /api/mlx/catalog`  the curated catalog with `installed`, `installing` and the memory verdict `fit` per entry
//! * `POST /api/mlx/download` `{ "id" }` starts the folder download (job `mlx:<id>`, progress in `/api/downloads`, kind `mlx`)
//! * `POST /api/mlx/remove`   `{ "id" }` deletes `models/mlx/<id>` (and an unfinished `<id>.partdir`, and the source note)
//! * `POST /api/mlx/inspect`  `{ "path" }` judges a model folder on disk without changing anything (gated: `err_mlx_platform`)
//! * `POST /api/mlx/import`   `{ "path" }` inspects the folder and, if it passes, makes it the model in use (never copied)
//! * `POST /api/mlx/hf/lookup` / `download` an MLX repository by Hugging Face address (`mlx_hf.rs`)
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    catalog_mlx::{self, MlxEntry},
    download::{mlx_folder::plain_folder_id, PartSpec},
    errcode::coded,
    fit::ModelSpec,
    hfmodel,
    server::{AppState, Shared},
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/mlx/catalog", get(catalog))
        .route("/mlx/download", post(download))
        .route("/mlx/remove", post(remove))
        .route("/mlx/inspect", post(inspect_route))
        .route("/mlx/import", post(import_route))
        .merge(crate::mlx_hf::routes())
        .merge(crate::st_api::routes())
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
}

/// Judges the model folder at `path` (never copied, never executed): the macOS gate first, then the folder rules, then every
/// check of `hfmodel::arch::inspect` (config, tokenizer, tensor names, shapes and data types of every shard; no weight is
/// read). Returns what the screen shows; the error is a coded string.
pub async fn inspect_path(st: &Shared, path: &str) -> Result<(PathBuf, Value), String> {
    let s = crate::config::Settings { model_path: path.trim().trim_matches('"').to_string(), ..Default::default() };
    // outside macOS only a FLOAT folder (Safetensors tab) passes; the answer for anything else, also for a path that does not
    // exist or is not a model folder, gets `err_mlx_no_model`; a real quantized folder keeps the macOS message
    if !hfmodel::gate::mlx_supported() && !hfmodel::folder::resolve(&st.paths, &s).is_ok_and(|d| hfmodel::gate::folder_is_float(&d)) {
        return Err(hfmodel::gate::refusal_for(&s, hfmodel::folder::resolve(&st.paths, &s).is_ok()));
    }
    let dir = hfmodel::folder::resolve(&st.paths, &s)?;
    let d2 = dir.clone();
    let f = tokio::task::spawn_blocking(move || hfmodel::arch::inspect(&d2)).await.map_err(|e| e.to_string())??;
    let fit_ctx = crate::fit_api::context(st, &Default::default()).await;
    let fit = fit_ctx.eval(&ModelSpec::of_file(&dir), &st.paths).to_json();
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let info = json!({
        "path": dir.display().to_string(), "name": name, "arch": f.arch, "quant": f.quant(), "layers": f.layers, "ctx": f.ctx,
        "tensors": { "q4": f.q4, "q8": f.q8, "float": f.float },
        "size": f.shard_bytes, "memory": f.engine_bytes, "fit": fit,
    });
    Ok((dir, info))
}

async fn inspect_route(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let (_, info) = inspect_path(&st, &b.path).await.map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(info))
}

/// Judges the folder and, only if every check passes, makes it the model in use (`model_path`, the same field a local GGUF
/// uses; the engine switches to the own engine as for any folder model). Nothing is copied.
async fn import_route(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let (dir, info) = inspect_path(&st, &b.path).await.map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    let mut new = st.settings.read().await.clone();
    new.model_path = dir.display().to_string();
    new.model = String::new();
    let Json(r) = crate::server::put_settings(State(st.clone()), Json(new)).await?;
    Ok(Json(json!({ "info": info, "restarted": r["restarted"], "message": r["message"] })))
}

#[derive(Deserialize)]
struct IdBody {
    id: String,
}

/// The job id of the downloads list for a catalog id.
pub fn job_id(id: &str) -> String {
    format!("mlx:{id}")
}

/// `models/mlx/<id>`.
fn folder_of(models: &Path, id: &str) -> PathBuf {
    models.join("mlx").join(id)
}

/// A catalog model is installed when its folder holds every file of the catalog (the download renames the folder into place
/// only when all of them are verified, so a partial folder is never counted).
pub fn is_installed(models: &Path, e: &MlxEntry) -> bool {
    let dir = folder_of(models, e.id);
    dir.is_dir() && e.files.iter().all(|f| dir.join(f.name).is_file())
}

/// The files of a download. `base`: the fake server of the tests (`BURITI_HF_BASE`), which replaces the Hugging Face origin;
/// the path (with the pinned revision) stays.
pub fn specs_of(e: &MlxEntry, base: Option<&str>) -> Vec<PartSpec> {
    e.files
        .iter()
        .map(|f| {
            let url = match (base, f.url.strip_prefix(crate::hf::PUBLIC_BASE)) {
                (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
                _ => f.url.to_string(),
            };
            PartSpec { url, name: f.name.to_string(), size: f.size, sha256: f.sha256.to_string() }
        })
        .collect()
}

fn base_of_tests() -> Option<String> {
    crate::hf::test_origin().map(|u| u.origin().ascii_serialization())
}

/// Starts the download of `e`. The gate is the caller's job.
pub fn start_install(st: &AppState, e: &'static MlxEntry) -> Result<String, String> {
    let specs = specs_of(e, base_of_tests().as_deref());
    let job = job_id(e.id);
    st.downloads.start_folder(st.paths.clone(), job.clone(), e.id.to_string(), specs)?;
    Ok(job)
}

async fn catalog(State(st): State<Shared>) -> Json<Value> {
    let running: Vec<String> = st.downloads.list().into_iter().filter(|p| p.state == "running").map(|p| p.id).collect();
    let fit_ctx = crate::fit_api::context(&st, &Default::default()).await;
    let entries: Vec<Value> = catalog_mlx::MLX_CATALOG
        .iter()
        .map(|e| {
            let installed = is_installed(&st.paths.models, e);
            // an installed folder is read from its own header; before that only the size of the weights is known
            let spec = if installed { ModelSpec::of_file(&folder_of(&st.paths.models, e.id)) } else { ModelSpec { weights_bytes: e.weights_size(), companion_bytes: 0, arch: crate::fit_data::row_for_mlx(e.id) } };
            json!({
                "id": e.id, "released": e.released, "name": e.name, "family": e.family, "arch": e.arch, "params_b": e.params_b, "bits": e.bits, "group": e.group,
                "size": e.total_size(), "license": e.license, "license_url": e.license_url, "ctx": e.ctx, "files": e.files.len(),
                "installed": installed,
                "installing": running.contains(&job_id(e.id)),
                "fit": fit_ctx.eval(&spec, &st.paths).to_json(),
                "note_key": e.note_key,
            })
        })
        .collect();
    // folders that are not catalog models: added by Hugging Face address (see `mlx_hf`) or put there by hand
    // (the float models of the Safetensors tab live in the same folder and have their own list)
    let catalog_ids: Vec<&str> = catalog_mlx::MLX_CATALOG.iter().map(|e| e.id).chain(crate::catalog_st::ST_CATALOG.iter().map(|e| e.id)).collect();
    let added: Vec<Value> = hfmodel::folder::list_installed(&st.paths)
        .into_iter()
        .filter_map(|v| {
            let id = v["name"].as_str()?.strip_prefix("mlx/")?.to_string();
            if catalog_ids.contains(&id.as_str()) {
                return None;
            }
            let spec = ModelSpec::of_file(&folder_of(&st.paths.models, &id));
            Some(json!({ "id": id, "size": v["size"], "source": crate::mlx_hf::read_source(&st.paths.models, &id), "fit": fit_ctx.eval(&spec, &st.paths).to_json() }))
        })
        .collect();
    Json(json!({ "supported": hfmodel::gate::mlx_supported(), "reason_code": hfmodel::gate::reason_code(), "entries": entries, "added": added }))
}

async fn download(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    if !hfmodel::gate::mlx_supported() {
        return Err((StatusCode::BAD_REQUEST, coded("err_mlx_platform", &[], "MLX models run only on macOS")));
    }
    let e = catalog_mlx::find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))?;
    let job = start_install(&st, e).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": job })))
}

/// Deletes `models/mlx/<id>` and `<id>.partdir`. Works for any plain id (also a folder that is not in the catalog). `true` when
/// the installed folder existed. A link is removed as a link, never followed.
pub fn remove_folder(st: &AppState, id: &str) -> Result<bool, String> {
    if !plain_folder_id(id) {
        return Err(coded("err_dl_plan", &[], "The list of files to download is not valid."));
    }
    let running = st.downloads.list().iter().any(|p| (p.id == job_id(id) || p.id == crate::st_api::job_id(id)) && p.state == "running");
    if running {
        return Err(coded("err_in_progress", &[], "Already in progress."));
    }
    let root = st.paths.models.join("mlx");
    let dir = root.join(id);
    let existed = std::fs::symlink_metadata(&dir).is_ok();
    for p in [dir, root.join(format!("{id}.partdir"))] {
        let Ok(md) = std::fs::symlink_metadata(&p) else { continue };
        let r = if md.file_type().is_symlink() {
            std::fs::remove_file(&p).or_else(|_| std::fs::remove_dir(&p))
        } else if md.is_dir() {
            std::fs::remove_dir_all(&p)
        } else {
            std::fs::remove_file(&p)
        };
        r.map_err(|e| coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}")))?;
    }
    // the note of a folder added by Hugging Face address goes with it
    let _ = std::fs::remove_file(crate::mlx_hf::note_path(&st.paths.models, id));
    Ok(existed)
}

async fn remove(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let removed = remove_folder(&st, &b.id).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "removed": removed })))
}

#[cfg(test)]
mod tests;
