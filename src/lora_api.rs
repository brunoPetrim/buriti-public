//! HTTP routes of the LoRA adapters (D127): list with the state of each one, validate a file against the current model,
//! add, remove and change the scale. The adapters live in `Settings::lora` (path and scale, nothing is copied or
//! uploaded); every change goes through `put_settings`, so a running engine reloads with the new set.

use std::path::Path;

use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    config::{LoraEntry, Paths, Settings},
    errcode::coded,
    native::lora::{self, Info},
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/lora", get(state))
        .route("/lora/validate", post(validate))
        .route("/lora/add", post(add))
        .route("/lora/remove", post(remove))
        .route("/lora/scale", post(scale))
        .route("/lora/choices", get(crate::lora_pick::choices))
}

fn err400(e: impl ToString) -> ApiErr {
    (StatusCode::BAD_REQUEST, e.to_string())
}

/// The image or audio companion of a model (`<name>.mmproj.gguf`): adapters are not applied to such models.
fn has_projector(model: &Path) -> bool {
    let stem = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    model.with_file_name(format!("{stem}.mmproj.gguf")).is_file()
}

/// Checks one adapter file against the model of the settings (when there is one) with the rules of the active engine.
pub fn check(s: &Settings, paths: &Paths, path: &str) -> Result<Info, String> {
    let p = Path::new(path);
    if !lora::valid_path(path) {
        return Err(coded("err_lora_path", &[], "Invalid adapter path: use the full path of a .gguf or .safetensors file."));
    }
    if !p.is_file() {
        return Err(coded("err_lora_missing", &[path], format!("Adapter file not found: {path}")));
    }
    let Ok(model) = s.model_file(paths) else {
        return lora::inspect(p); // no model chosen yet: only what the file itself says
    };
    let base = lora::open_base(&model)?;
    let own = s.engine_kind == "native";
    let info = lora::inspect_against(p, &base, own)?;
    if own && has_projector(&model) {
        return Err(coded("err_lora_multimodal", &[], "LoRA adapters are not applied to models with image or audio input."));
    }
    Ok(info)
}

fn file_name(p: &str) -> String {
    Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| p.to_string())
}

fn describe_one(s: &Settings, paths: &Paths, e: &LoraEntry, engine_ready: bool) -> Value {
    let live = lora::live().filter(|l| l.engine == s.engine_kind && l.applied.iter().any(|a| a == &e.path));
    match check(s, paths, &e.path) {
        Ok(info) => json!({
            "path": e.path, "name": file_name(&e.path), "scale": e.scale,
            "state": if engine_ready && live.is_some() { "active" } else { "ready" },
            "reason": Value::Null, "info": info,
        }),
        Err(reason) => json!({ "path": e.path, "name": file_name(&e.path), "scale": e.scale, "state": "error", "reason": reason, "info": Value::Null }),
    }
}

fn describe(s: &Settings, paths: &Paths, engine_ready: bool) -> Value {
    let items: Vec<Value> = s.lora.iter().map(|e| describe_one(s, paths, e, engine_ready)).collect();
    let usable = items.iter().any(|i| i["state"] != "error" && i["scale"].as_f64().unwrap_or(0.0) > 0.0);
    let mem: u64 = items.iter().filter_map(|i| i["info"]["memory_bytes"].as_u64()).sum();
    let model = s.model_file(paths).ok();
    let arch = model.as_deref().and_then(|m| lora::open_base(m).ok()).and_then(|g| g.meta.get("general.architecture").and_then(|v| v.as_str().map(str::to_string)));
    json!({
        "adapters": items,
        "engine": s.engine_kind,
        "model": model.as_deref().map(|m| file_name(&m.display().to_string())),
        "arch": arch,
        // the own engine applies adapters on the CPU only: with a GPU processor chosen it computes on the CPU instead
        "cpu_fallback": s.engine_kind == "native" && s.processor != "cpu" && usable,
        "memory_bytes": mem,
        "max_adapters": lora::MAX_ADAPTERS,
        "max_file_mb": lora::MAX_FILE_BYTES >> 20,
        "own_archs": lora::OWN_ARCHS,
    })
}

async fn engine_ready(st: &Shared) -> bool {
    crate::server::active(st).await.status().await.state == "ready"
}

async fn state(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let s = crate::fallback::effective(&st.engines, &*st.settings.read().await); // the engine that really serves (D203 fall back)
    let ready = engine_ready(&st).await;
    let paths = st.paths.clone();
    tokio::task::spawn_blocking(move || describe(&s, &paths, ready)).await.map(Json).map_err(|e| err400(e))
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
    #[serde(default)]
    scale: Option<f32>,
}

async fn validate(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let s = crate::fallback::effective(&st.engines, &*st.settings.read().await);
    let paths = st.paths.clone();
    let path = b.path.trim().trim_matches('"').to_string();
    tokio::task::spawn_blocking(move || check(&s, &paths, &path))
        .await
        .map_err(err400)?
        .map(|i| Json(json!({ "ok": true, "info": i })))
        .map_err(err400)
}

/// Saves the new list through the settings route (which restarts a running engine) and tells what happened.
pub(crate) async fn commit(st: Shared, list: Vec<LoraEntry>, extra: Value) -> Result<Json<Value>, ApiErr> {
    let mut new = st.settings.read().await.clone();
    new.lora = list;
    let Json(r) = crate::server::put_settings(State(st.clone()), Json(new)).await?;
    let mut out = json!({ "ok": true, "restarted": r["restarted"], "message": r["message"], "lora": r["settings"]["lora"] });
    if let (Some(o), Some(e)) = (out.as_object_mut(), extra.as_object()) {
        o.extend(e.clone());
    }
    Ok(Json(out))
}

async fn add(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let s = st.settings.read().await.clone();
    let path = b.path.trim().trim_matches('"').to_string();
    let scale = lora::clamp_scale(b.scale.unwrap_or(1.0));
    let same = |a: &str, b: &str| if cfg!(windows) { a.eq_ignore_ascii_case(b) } else { a == b };
    if s.lora.iter().any(|e| same(&e.path, &path)) {
        return Err(err400(coded("err_lora_dup", &[], "This adapter is already in the list.")));
    }
    if s.lora.len() >= lora::MAX_ADAPTERS {
        let n = lora::MAX_ADAPTERS.to_string();
        return Err(err400(coded("err_lora_too_many", &[&n], format!("At most {n} adapters can be active."))));
    }
    let paths = st.paths.clone();
    let (s2, p2) = (crate::fallback::effective(&st.engines, &s), path.clone());
    // an adapter that does not fit the current model is refused here, with the reason, and nothing is saved
    let info = tokio::task::spawn_blocking(move || check(&s2, &paths, &p2)).await.map_err(err400)?.map_err(err400)?;
    let mut list = s.lora.clone();
    list.push(LoraEntry { path, scale });
    commit(st, list, json!({ "info": info })).await
}

async fn remove(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let s = st.settings.read().await.clone();
    let path = b.path.trim().trim_matches('"').to_string();
    let same = |a: &str| if cfg!(windows) { a.eq_ignore_ascii_case(&path) } else { a == path };
    if !s.lora.iter().any(|e| same(&e.path)) {
        return Err((StatusCode::NOT_FOUND, coded("err_lora_notlisted", &[], "This adapter is not in the list.")));
    }
    let list = s.lora.iter().filter(|e| !same(&e.path)).cloned().collect();
    commit(st, list, json!({})).await
}

async fn scale(State(st): State<Shared>, Json(b): Json<PathBody>) -> Result<Json<Value>, ApiErr> {
    let s = st.settings.read().await.clone();
    let path = b.path.trim().trim_matches('"').to_string();
    let same = |a: &str| if cfg!(windows) { a.eq_ignore_ascii_case(&path) } else { a == path };
    if !s.lora.iter().any(|e| same(&e.path)) {
        return Err((StatusCode::NOT_FOUND, coded("err_lora_notlisted", &[], "This adapter is not in the list.")));
    }
    let new = lora::clamp_scale(b.scale.unwrap_or(1.0));
    let list = s.lora.iter().map(|e| if same(&e.path) { LoraEntry { path: e.path.clone(), scale: new } } else { e.clone() }).collect();
    commit(st, list, json!({ "scale": new })).await
}
