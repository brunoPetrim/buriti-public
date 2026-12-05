//! HTTP routes of the MLX feature (task T6). The data routes (`GET /api/mlx/catalog`) and `remove` work on every platform; the
//! download is gated by `hfmodel::gate` (`err_mlx_platform` on a system that cannot run MLX models).
//!
//! * `GET  /api/mlx/catalog`  the curated catalog with `installed`, `installing` and the memory verdict `fit` per entry
//! * `POST /api/mlx/download` `{ "id" }` starts the folder download (job `mlx:<id>`, progress in `/api/downloads`, kind `mlx`)
//! * `POST /api/mlx/remove`   `{ "id" }` deletes `models/mlx/<id>` (and an unfinished `<id>.partdir`)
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
    Router::new().route("/mlx/catalog", get(catalog)).route("/mlx/download", post(download)).route("/mlx/remove", post(remove))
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
            let spec = if installed { ModelSpec::of_file(&folder_of(&st.paths.models, e.id)) } else { ModelSpec { weights_bytes: e.weights_size(), companion_bytes: 0, arch: None } };
            json!({
                "id": e.id, "name": e.name, "family": e.family, "arch": e.arch, "params_b": e.params_b, "bits": e.bits, "group": e.group,
                "size": e.total_size(), "license": e.license, "license_url": e.license_url, "ctx": e.ctx, "files": e.files.len(),
                "installed": installed,
                "installing": running.contains(&job_id(e.id)),
                "fit": fit_ctx.eval(&spec, &st.paths).to_json(),
                "note_key": e.note_key,
            })
        })
        .collect();
    Json(json!({ "supported": hfmodel::gate::mlx_supported(), "reason_code": hfmodel::gate::reason_code(), "entries": entries }))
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
    let running = st.downloads.list().iter().any(|p| p.id == job_id(id) && p.state == "running");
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
    Ok(existed)
}

async fn remove(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let removed = remove_folder(&st, &b.id).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "removed": removed })))
}

#[cfg(test)]
mod tests;
