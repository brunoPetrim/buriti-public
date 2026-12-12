//! HTTP routes of the Safetensors tab: plain FLOAT Hugging Face folders (bf16 / f16 / f32) for the own engine, on every platform.
//!
//! * `GET  /api/st/catalog`     the curated catalog (`catalog_st.rs`) with `installed`, `installing`, `fit`, and `added` (float
//!   folders that are not catalog models: added by Hugging Face address or picked on disk and put in the models folder)
//! * `POST /api/st/download`    `{ "id" }` starts the folder download (job `st:<id>`, kind `st`, progress in `/api/downloads`)
//! * `POST /api/st/remove`      `{ "id" }` deletes `models/mlx/<id>` (same code as the MLX tab)
//! * `POST /api/st/inspect`     `{ "path" }` judges a folder on disk (never copied, never executed); refuses a quantized one
//! * `POST /api/st/import`      `{ "path" }` inspects the folder and, if it is a float model, makes it the model in use
//! * `POST /api/st/hf/download` `{ "input" }` a float repository by Hugging Face address (the lookup is `/api/mlx/hf/lookup`)
//!
//! Folders live in `models/mlx/<id>` like every folder model, so selecting, loading, listing and "Convert to GGUF"
//! (`/api/convert/*`, D151, `model: "mlx/<id>"`) are the existing code. What differs from the MLX routes is the gate: a float folder
//! is allowed on every system (`hfmodel::gate::folder_is_float`, judged from the folder), a quantized one is refused here with
//! `err_st_not_float` (use the MLX tab) and, off macOS, with `err_mlx_platform` as before.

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
    catalog_st::{self, StEntry},
    download::PartSpec,
    errcode::coded,
    fit::ModelSpec,
    hfmodel,
    server::{AppState, Shared},
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/st/catalog", get(catalog))
        .route("/st/download", post(download))
        .route("/st/remove", post(remove))
        .route("/st/inspect", post(inspect_route))
        .route("/st/import", post(import_route))
        .route("/st/hf/download", post(hf_download))
}

/// The job id of the downloads list for a catalog id (kind `st`).
pub fn job_id(id: &str) -> String {
    format!("st:{id}")
}

fn folder_of(models: &Path, id: &str) -> PathBuf {
    models.join("mlx").join(id)
}

/// Installed when the folder holds every file of the catalog (the download renames the folder into place only when all of them
/// are verified, so a partial folder is never counted).
pub fn is_installed(models: &Path, e: &StEntry) -> bool {
    let dir = folder_of(models, e.id);
    dir.is_dir() && e.files.iter().all(|f| dir.join(f.name).is_file())
}

/// The files of a download. `base`: the fake server of the tests (`BURITI_HF_BASE`), which replaces the Hugging Face origin.
pub fn specs_of(e: &StEntry, base: Option<&str>) -> Vec<PartSpec> {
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

/// Starts the download of `e` (job `st:<id>`, kind `st`).
pub fn start_install(st: &AppState, e: &'static StEntry) -> Result<String, String> {
    let specs = specs_of(e, base_of_tests().as_deref());
    let job = job_id(e.id);
    st.downloads.start_folder_kind("st", st.paths.clone(), job.clone(), e.id.to_string(), specs, None)?;
    Ok(job)
}

async fn catalog(State(st): State<Shared>) -> Json<Value> {
    let running: Vec<String> = st.downloads.list().into_iter().filter(|p| p.state == "running").map(|p| p.id).collect();
    let fit_ctx = crate::fit_api::context(&st, &Default::default()).await;
    let entries: Vec<Value> = catalog_st::ST_CATALOG
        .iter()
        .map(|e| {
            let installed = is_installed(&st.paths.models, e);
            let spec = if installed { ModelSpec::of_file(&folder_of(&st.paths.models, e.id)) } else { ModelSpec { weights_bytes: e.weights_size(), companion_bytes: 0, arch: crate::fit_data::row_for_st(e.id) } };
            json!({
                "id": e.id, "released": e.released, "name": e.name, "family": e.family, "arch": e.arch, "params_b": e.params_b, "dtype": e.dtype,
                "size": e.total_size(), "weights": e.weights_size(), "ram": e.ram_bytes(), "license": e.license, "license_url": e.license_url,
                "ctx": e.ctx, "langs": e.langs, "uses": e.uses, "evidence": e.evidence, "files": e.files.len(),
                "installed": installed, "installing": running.contains(&job_id(e.id)),
                "fit": fit_ctx.eval(&spec, &st.paths).to_json(),
                "note_key": e.note_key,
            })
        })
        .collect();
    // float folders that are not catalog models (the MLX catalog ones are quantized by definition and are skipped by the float test)
    let known: Vec<&str> = catalog_st::ST_CATALOG.iter().map(|e| e.id).chain(crate::catalog_mlx::MLX_CATALOG.iter().map(|e| e.id)).collect();
    let added: Vec<Value> = hfmodel::folder::list_installed(&st.paths)
        .into_iter()
        .filter_map(|v| {
            let id = v["name"].as_str()?.strip_prefix("mlx/")?.to_string();
            let dir = folder_of(&st.paths.models, &id);
            if known.contains(&id.as_str()) || !hfmodel::gate::folder_is_float(&dir) {
                return None;
            }
            let spec = ModelSpec::of_file(&dir);
            Some(json!({ "id": id, "size": v["size"], "source": crate::mlx_hf::read_source(&st.paths.models, &id), "fit": fit_ctx.eval(&spec, &st.paths).to_json() }))
        })
        .collect();
    Json(json!({ "entries": entries, "added": added }))
}

#[derive(Deserialize)]
struct IdBody {
    id: String,
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
}

#[derive(Deserialize)]
struct InputBody {
    input: String,
}

async fn download(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog_st::find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))?;
    let job = start_install(&st, e).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": job })))
}

async fn remove(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let removed = crate::mlx_api::remove_folder(&st, &b.id).map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "removed": removed })))
}

fn not_float(what: &str) -> String {
    coded("err_st_not_float", &[what], format!("{what} is quantized (MLX format). The Safetensors tab takes plain float models; use the MLX tab for it."))
}

/// `mlx_api::inspect_path` (which already refuses everything but a float folder outside macOS and never reads a weight) plus the
/// rule of this tab: only float, also on macOS.
async fn inspect_float(st: &Shared, path: &str) -> Result<(PathBuf, Value), String> {
    let (dir, info) = crate::mlx_api::inspect_path(st, path).await?;
    if info["quant"] != "float" || !hfmodel::gate::folder_is_float(&dir) {
        return Err(not_float(info["name"].as_str().unwrap_or("This folder")));
    }
    Ok((dir, info))
}

async fn inspect_route(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let (_, info) = inspect_float(&st, &b.path).await.map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(info))
}

/// Judges the folder and, only if it is a float model, makes it the model in use (`model_path`; the engine switches to the own
/// engine as for any folder model). Nothing is copied.
async fn import_route(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let (dir, info) = inspect_float(&st, &b.path).await.map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    let mut new = st.settings.read().await.clone();
    new.model_path = dir.display().to_string();
    new.model = String::new();
    let Json(r) = crate::server::put_settings(State(st.clone()), Json(new)).await?;
    Ok(Json(json!({ "info": info, "restarted": r["restarted"], "message": r["message"] })))
}

async fn hf_download(State(st): State<Shared>, Json(b): Json<InputBody>) -> Result<Json<Value>, ApiErr> {
    crate::mlx_hf::download_impl(&st, &b.input, true).await
}

#[cfg(test)]
mod tests;
