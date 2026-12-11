//! `GET /api/helpme/plan`: what the modal shows before anything starts: the machine, the models that are installed and the small ones that
//! could be downloaded, whether llama.cpp is there, and rough times. Nothing is loaded, downloaded or started to answer it.

use std::path::PathBuf;

use serde_json::{json, Value};

use super::{
    golden,
    job,
    steps::{machine, model::ModelRef},
};
use crate::{
    catalog::{self, CatalogEntry},
    fit_api::{self, Overrides},
    server::{active, Shared},
};

/// Largest catalog file the battery offers to download (bytes): small models only.
pub const DOWNLOAD_MAX_BYTES: u64 = 2_700_000_000;
const DOWNLOAD_LIST_MAX: usize = 16;
/// About how big the llama.cpp package is (MB), for the plan and the disk check.
pub const LLAMA_DOWNLOAD_MB: u64 = 60;

pub fn est_minutes_for(size_bytes: u64) -> u64 {
    2 + (size_bytes as f64 / 1_073_741_824.0 * 2.0).ceil() as u64
}

pub struct Installed {
    pub model: ModelRef,
    pub fits: String,
    pub has_golden: bool,
}

fn fits_word(v: &str) -> String {
    match v {
        "no_fit" => "nofit".to_string(),
        "fits" | "tight" | "unknown" => v.to_string(),
        _ => "unknown".to_string(),
    }
}

/// The chat models the user has: the `.gguf` files of the models folder (one entry per split model) and the file the settings point to
/// when it lives elsewhere. Embedding models, rerankers and projector files are not chat models and are left out.
pub async fn installed(st: &Shared) -> Vec<Installed> {
    let fc = fit_api::context(st, &Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let dir = st.paths.models.clone();
    let mut files: Vec<(String, PathBuf, u64, String, String)> = vec![]; // id, path, size, setting model, setting path
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.to_ascii_lowercase().ends_with(".gguf") || name.to_ascii_lowercase().contains("mmproj") {
                continue;
            }
            if catalog::CATALOG.iter().any(|c| (c.embedding || c.rerank) && c.file == name) || crate::split::is_later_shard(&name) {
                continue;
            }
            let mut size = e.metadata().map(|m| m.len()).unwrap_or(0);
            if crate::split::is_first(&name) {
                match crate::split::group_in(&dir, &name) {
                    Some((_, total)) => size = total,
                    None => continue,
                }
            }
            files.push((name.clone(), dir.join(&name), size, name, String::new()));
        }
    }
    // the model the settings point to, when it is outside the models folder
    let mp = st.settings.read().await.model_path.clone();
    if !mp.is_empty() {
        let p = PathBuf::from(&mp);
        if p.is_file() && p.parent() != Some(dir.as_path()) && crate::config::is_gguf(&p) {
            let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if !files.iter().any(|f| f.0 == name) {
                files.push((name, p, size, String::new(), mp));
            }
        }
    }
    files.sort_by(|a, b| a.2.cmp(&b.2).then(a.0.cmp(&b.0)));
    files
        .into_iter()
        .map(|(id, path, size, sm, sp)| {
            let fits = fits_word(fc.file_json(&path, &st.paths)["verdict"].as_str().unwrap_or("unknown"));
            let has_golden = !golden::by_size(size).is_empty();
            // the entry outside the models folder is named `current` for the start request (a path never travels)
            let ref_id = if sp.is_empty() { id.clone() } else { "current".to_string() };
            Installed { model: ModelRef { id: ref_id, name: id, path, size, setting_model: sm, setting_path: sp, sha: None }, fits, has_golden }
        })
        .collect()
}

/// Small catalog models the own engine runs, not installed, that fit this machine; those with a golden first.
pub async fn downloadable(st: &Shared) -> Vec<(&'static CatalogEntry, bool)> {
    let fc = fit_api::context(st, &Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let mut v: Vec<(&'static CatalogEntry, bool)> = catalog::CATALOG
        .iter()
        .filter(|e| e.size <= DOWNLOAD_MAX_BYTES && e.native && !e.embedding && !e.rerank && catalog::parts_for(e.id).is_none() && catalog::mmproj_for(e.id).is_none())
        .filter(|e| !catalog::is_installed(&st.paths.models, e))
        .filter(|e| fc.catalog_json(e, &st.paths)["verdict"].as_str() != Some("no_fit"))
        .map(|e| (e, golden::by_sha(e.sha256).is_some()))
        .collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.size.cmp(&b.0.size)));
    v.truncate(DOWNLOAD_LIST_MAX);
    v
}

pub async fn build(st: &Shared) -> Value {
    let b = machine::basic(st);
    let gpus = machine::gpus_json().await;
    let gpu_available = gpus.iter().any(|g| g["software"] != true);
    let inst = installed(st).await;
    let dl = downloadable(st).await;
    let status = active(st).await.status().await;
    let current = {
        let s = st.settings.read().await;
        let name = crate::openai::model_id(&s);
        (matches!(status.state, "ready" | "starting" | "sleeping") && !name.is_empty()).then_some(name)
    };
    let running = job::current(st.port).is_some_and(|j| j.is_active());
    json!({
        "machine": {
            "os": b.os, "arch": b.arch, "cores": b.cores, "ram_mb": b.ram_mb, "free_disk_mb": b.free_disk_mb, "gpus": gpus,
        },
        "models": {
            "installed": inst.iter().map(|i| json!({
                "id": i.model.id, "file": i.model.name, "name": i.model.name, "size_mb": i.model.size / 1_048_576,
                "fits": i.fits, "has_golden": i.has_golden, "est_minutes": est_minutes_for(i.model.size),
            })).collect::<Vec<_>>(),
            "downloadable": dl.iter().map(|(e, g)| json!({
                "id": e.id, "name": e.name, "size_mb": e.size / 1_048_576, "has_golden": g, "installed": false, "est_minutes": est_minutes_for(e.size),
            })).collect::<Vec<_>>(),
        },
        "llama": { "installed": st.paths.engine_binary().is_file(), "download_mb": LLAMA_DOWNLOAD_MB, "build": Value::Null },
        "gpu_available": gpu_available,
        "current_model": current,
        "est_minutes": { "base": 2, "per_model": 4, "llama": 8, "gpu": 5 },
        "running": running,
    })
}
