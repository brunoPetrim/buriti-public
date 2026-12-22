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

/// Largest catalog file the battery offers to download on a small computer (bytes): small models only.
pub const DOWNLOAD_MAX_BYTES: u64 = 2_700_000_000;
/// The cut never goes above this, whatever the memory (the battery is a quick check, not a download manager).
pub const DOWNLOAD_HARD_MAX_BYTES: u64 = 7_000_000_000;
pub const DOWNLOAD_LIST_MAX: usize = 20;
const MLX_LIST_MAX: usize = 8;

/// Models added recently to the catalog that the battery always offers (when they run on the own engine and the memory check does not
/// say "does not fit"), even when they are above the size cut of a small computer. Data only: add the id of a new model here.
pub const RECENT_IDS: &[&str] = &["qwen3.5-4b", "jan-v3.5-4b", "minicpm5-1b", "minicpm5-2b", "lfm2.5-1.2b", "lfm3-1.7b", "qwen2.5-coder-0.5b"];
/// The same for models whose catalog id this file does not know yet: a lower-case piece of the catalog NAME (SEA-LION 4B text, Granite 4.2 3B,
/// SmolLM3 3B, Ornith 9B, GigaChat 3.1 10B).
pub const RECENT_NAME_HINTS: &[&str] = &["sea-lion", "granite 4.2", "smollm3", "ornith", "gigachat"];

pub fn is_recent(e: &CatalogEntry) -> bool {
    if super::plant(8) {
        return false; // planted bug: the recent models get no special place
    }
    RECENT_IDS.contains(&e.id) || {
        let n = e.name.to_ascii_lowercase();
        RECENT_NAME_HINTS.iter().any(|h| n.contains(h))
    }
}

/// The size cut for this computer: a quarter of its memory, never below the small-computer cut and never above the hard one.
pub fn size_cap_bytes(ram_mb: u64) -> u64 {
    (ram_mb.saturating_mul(1_048_576) / 4).clamp(DOWNLOAD_MAX_BYTES, DOWNLOAD_HARD_MAX_BYTES)
}

/// May the battery offer (and accept the download of) this catalog model on a computer with `ram_mb` of memory? The memory CHECK
/// ("does not fit") is a separate filter applied by the callers.
pub fn offerable(e: &CatalogEntry, ram_mb: u64) -> bool {
    !e.embedding && !e.rerank && e.size <= DOWNLOAD_HARD_MAX_BYTES && (e.size <= size_cap_bytes(ram_mb) || is_recent(e))
}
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

fn by_golden_then_size(a: &(&'static CatalogEntry, bool), b: &(&'static CatalogEntry, bool)) -> std::cmp::Ordering {
    b.1.cmp(&a.1).then(a.0.size.cmp(&b.0.size))
}

/// Does the download list of the battery offer this catalog model on a computer with `ram_mb`? The models the own engine runs (verified, and
/// since 2026-12-22 the EXPERIMENTAL ones too: the owner wants the battery to be how they are tried on other machines; the page marks them),
/// in one file and without a vision projector, that are small for the machine.
pub fn battery_candidate(e: &CatalogEntry, ram_mb: u64) -> bool {
    let runs_on_the_own_engine = if super::plant(9) { e.native } else { catalog::own_engine_tries(e) }; // planted bug 9: experimental models are left out
    offerable(e, ram_mb) && runs_on_the_own_engine && catalog::parts_for(e.id).is_none() && catalog::mmproj_for(e.id).is_none()
}

/// Catalog models the own engine runs (verified or experimental), not installed, that fit this machine and are small for it (the size cut
/// grows with the memory; the recently added ones are always offered); those with a golden first. A model without a golden is listed too
/// (`has_golden` false).
pub async fn downloadable(st: &Shared) -> Vec<(&'static CatalogEntry, bool)> {
    let fc = fit_api::context(st, &Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let ram_mb = machine::basic(st).ram_mb;
    let mut v: Vec<(&'static CatalogEntry, bool)> = catalog::CATALOG
        .iter()
        .filter(|e| battery_candidate(e, ram_mb))
        .filter(|e| !catalog::is_installed(&st.paths.models, e))
        .filter(|e| fc.catalog_json(e, &st.paths)["verdict"].as_str() != Some("no_fit"))
        .map(|e| (e, golden::by_sha(e.sha256).is_some()))
        .collect();
    v.sort_by(by_golden_then_size);
    if v.len() > DOWNLOAD_LIST_MAX {
        // the recent models keep their places; the rest fills what is left (the list is then ordered again)
        let (mut keep, rest): (Vec<_>, Vec<_>) = v.into_iter().partition(|(e, _)| is_recent(e));
        keep.truncate(DOWNLOAD_LIST_MAX);
        let room = DOWNLOAD_LIST_MAX - keep.len();
        keep.extend(rest.into_iter().take(room));
        keep.sort_by(by_golden_then_size);
        v = keep;
    }
    v
}

/// An MLX folder the user has (under `models/mlx`), as the battery sees it.
pub struct MlxInstalled {
    /// `mlx/<folder>`: the id of the start request and the name of the settings
    pub id: String,
    pub dir: PathBuf,
    pub size: u64,
    pub fits: String,
    /// the folder is a catalog entry (the battery claims it works) and not one the user added
    pub catalog: bool,
}

/// The MLX folders of the models folder, quantized ones only (the float folders of the Safetensors tab are another feature). Empty where the
/// gate says this system cannot run MLX models.
pub async fn mlx_installed(st: &Shared) -> Vec<MlxInstalled> {
    if !super::mlx_ok(st.port) {
        return vec![];
    }
    let fc = fit_api::context(st, &Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let mut v: Vec<MlxInstalled> = crate::hfmodel::folder::list_installed(&st.paths)
        .into_iter()
        .filter_map(|j| {
            let id = j["name"].as_str()?.to_string();
            let folder = id.strip_prefix("mlx/")?.to_string();
            if crate::catalog_st::ST_CATALOG.iter().any(|e| e.id == folder) {
                return None;
            }
            let dir = st.paths.models.join("mlx").join(&folder);
            if crate::hfmodel::gate::folder_is_float(&dir) {
                return None;
            }
            let fits = fits_word(fc.file_json(&dir, &st.paths)["verdict"].as_str().unwrap_or("unknown"));
            Some(MlxInstalled { catalog: crate::catalog_mlx::find(&folder).is_some(), id, dir, size: j["size"].as_u64().unwrap_or(0), fits })
        })
        .collect();
    v.sort_by(|a, b| a.size.cmp(&b.size).then(a.id.cmp(&b.id)));
    v
}

/// Small catalog MLX folders, not installed, that fit this machine (only where MLX models can run).
pub async fn mlx_downloadable(st: &Shared) -> Vec<&'static crate::catalog_mlx::MlxEntry> {
    if !super::mlx_ok(st.port) {
        return vec![];
    }
    let fc = fit_api::context(st, &Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let cap = size_cap_bytes(machine::basic(st).ram_mb);
    let mut v: Vec<&'static crate::catalog_mlx::MlxEntry> = crate::catalog_mlx::MLX_CATALOG
        .iter()
        .filter(|e| e.total_size() <= cap && !crate::mlx_api::is_installed(&st.paths.models, e))
        .filter(|e| {
            let spec = crate::fit::ModelSpec { weights_bytes: e.weights_size(), companion_bytes: 0, arch: crate::fit_data::row_for_mlx(e.id) };
            let fit = fc.eval(&spec, &st.paths).to_json();
            fit["verdict"].as_str() != Some("no_fit")
        })
        .collect();
    v.sort_by_key(|e| e.total_size());
    v.truncate(MLX_LIST_MAX);
    v
}

pub async fn build(st: &Shared) -> Value {
    let b = machine::basic(st);
    let gpus = machine::gpus_json().await;
    let gpu_available = gpus.iter().any(|g| g["software"] != true);
    let inst = installed(st).await;
    let dl = downloadable(st).await;
    let mlx_inst = mlx_installed(st).await;
    let mlx_dl = mlx_downloadable(st).await;
    let status = active(st).await.status().await;
    let current = {
        let s = st.settings.read().await;
        let name = crate::openai::model_id(&s);
        (matches!(status.state, "ready" | "starting" | "sleeping") && !name.is_empty()).then_some(name)
    };
    let running = job::current(st.port).is_some_and(|j| j.is_active());
    let (videos, videos_nofit) = super::steps::video::plan_rows(st.port, &st.paths.models);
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
                "experimental": catalog::native_state(e) == "experimental",
            })).collect::<Vec<_>>(),
        },
        // MLX folders: the lists are empty (and `supported` false) where the gate says this system cannot run them; the battery then
        // reports the step as SKIPPED with the reason
        "mlx": {
            "supported": super::mlx_ok(st.port),
            "reason_code": if super::mlx_ok(st.port) { Value::Null } else { json!("err_mlx_platform") },
            "installed": mlx_inst.iter().map(|i| json!({
                "id": i.id, "name": i.id, "size_mb": i.size / 1_048_576, "fits": i.fits, "has_golden": false, "est_minutes": est_minutes_for(i.size),
            })).collect::<Vec<_>>(),
            "downloadable": mlx_dl.iter().map(|e| json!({
                "id": e.id, "name": e.name, "size_mb": e.total_size() / 1_048_576, "has_golden": false, "installed": false, "est_minutes": est_minutes_for(e.total_size()),
            })).collect::<Vec<_>>(),
        },
        "clip": {
            "name": crate::photos::MODEL_NAME, "installed": crate::photos::installed(&st.paths.models),
            "size_mb": crate::photos::FILES.iter().map(|f| f.2).sum::<u64>() / 1_048_576,
            "fits": if b.ram_free_mb >= super::steps::extra::CLIP_RAM_MB { "fits" } else { "nofit" },
        },
        // image models are never downloaded by the battery: only the ones already there
        "images": crate::imagegen::catalog::all().into_iter().filter(|e| crate::imagegen::catalog::is_installed(&st.paths.models, e)).map(|e| json!({
            "id": e.id, "name": e.name, "size_mb": e.files.iter().map(|f| f.size).sum::<u64>() / 1_048_576,
            "fits": if crate::imagegen::api::fit_json(e, st.port)["verdict"] == "no_fit" { "nofit" } else { "fits" },
        })).collect::<Vec<_>>(),
        // video models are never downloaded by the battery: only the installed ones whose tiny clip fits the memory; the others are named apart with the reason
        "videos": videos,
        "videos_nofit": videos_nofit,
        "llama": { "installed": st.paths.engine_binary().is_file(), "download_mb": LLAMA_DOWNLOAD_MB, "build": Value::Null },
        "gpu_available": gpu_available,
        "current_model": current,
        "est_minutes": { "base": 2, "per_model": 4, "llama": 8, "gpu": 5 },
        "running": running,
    })
}
