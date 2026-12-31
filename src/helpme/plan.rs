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
/// MLX folders that wait for a run on a Mac before the experimental mark is removed (owner, 2026-12-29): offered first and above the size cut, when they fit.
pub const MLX_WANTED: &[&str] = &["phi-3.5-mini-instruct-4bit", "gemma-3-4b-it-qat-4bit"];
/// The wanted folders keep their places when the list is cut; the smallest of the others fill the rest.
fn cut_mlx(mut v: Vec<&'static crate::catalog_mlx::MlxEntry>) -> Vec<&'static crate::catalog_mlx::MlxEntry> {
    v.sort_by_key(|e| (!MLX_WANTED.contains(&e.id), e.total_size()));
    v.truncate(MLX_LIST_MAX);
    v.sort_by_key(|e| e.total_size());
    v
}

/// Models added recently to the catalog that the battery always offers (when they run on the own engine and the memory check does not
/// say "does not fit"), even when they are above the size cut of a small computer. Data only: add the id of a new model here.
pub const RECENT_IDS: &[&str] = &["occ-4b", "qwen3.5-4b", "jan-v3.5-4b", "minicpm5-1b", "minicpm5-2b", "lfm2.5-1.2b", "lfm3-1.7b", "qwen2.5-coder-0.5b", "qwen3-4b-2507", "hy-mt3-1.8b", "afrislm-2b", "ternary-bonsai-2-2b", "ternary-bonsai-2-9b", "gemma3-270m"];
/// The same for models whose catalog id this file does not know yet: a lower-case piece of the catalog NAME (SEA-LION 4B text, Granite 4.2 3B and 8B,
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
    // a model that only translates has its own step (`steps/translate.rs`); embedding models are recorded only when they are installed
    (!e.embedding || super::steps::translate::is_one(e)) && !e.rerank && e.size <= DOWNLOAD_HARD_MAX_BYTES && (e.size <= size_cap_bytes(ram_mb) || is_recent(e))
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
    let v: Vec<&'static crate::catalog_mlx::MlxEntry> = crate::catalog_mlx::MLX_CATALOG
        .iter()
        .filter(|e| (e.total_size() <= cap || MLX_WANTED.contains(&e.id)) && !crate::mlx_api::is_installed(&st.paths.models, e))
        .filter(|e| {
            let spec = crate::fit::ModelSpec { weights_bytes: e.weights_size(), companion_bytes: 0, arch: crate::fit_data::row_for_mlx(e.id) };
            let fit = fc.eval(&spec, &st.paths).to_json();
            fit["verdict"].as_str() != Some("no_fit")
        })
        .collect();
    cut_mlx(v)
}

/// Most that "everything" downloads, in MB (the bigger models are never part of it).
const EVERYTHING_MB: u64 = 12_000;

/// A model that could be downloaded, as the choice "everything" looks at it.
struct Pick {
    id: String,
    family: String,
    golden: bool,
    mb: u64,
}

/// What "everything" downloads: first the smallest model of each family the computer does not have yet (one with a recorded answer when there is
/// one), then other models with a recorded answer, while the budget lasts. `c` comes in the order of the page (recorded answer first, then size).
fn everything(c: &[Pick], have: &[String], budget_mb: u64, max: usize) -> Vec<String> {
    let mut seen: Vec<&str> = have.iter().map(String::as_str).collect();
    let mut out: Vec<String> = vec![];
    let mut left = budget_mb;
    for one_each in [true, false] {
        for p in c {
            let wanted = if one_each { !seen.contains(&p.family.as_str()) } else { p.golden && !out.contains(&p.id) };
            if wanted && p.mb <= left && out.len() < max {
                left -= p.mb;
                seen.push(&p.family);
                out.push(p.id.clone());
            }
        }
    }
    out
}

fn family_of(arch: Option<crate::fit::Arch>, id: &str) -> String {
    arch.map_or(id.to_string(), |a| a.name)
}

/// `lang` = the language of the page (for the voice "everything" adds).
pub async fn build(st: &Shared, lang: &str) -> Value {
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
    let bigger = super::steps::bigger::json_of(&super::steps::bigger::offered(st).await);
    let whispers = super::steps::speech::whispers(&st.paths.whisper_models_dir()).len();
    let voices = super::steps::speech::voices(&st.paths.models).len();
    // "everything": the downloads it ticks, the small models of the kinds that are not installed, and the kinds it cannot add
    let budget = EVERYTHING_MB.min(b.free_disk_mb.map_or(EVERYTHING_MB, |f| f / 2));
    let have: Vec<String> = inst.iter().filter(|i| i.fits != "nofit").filter_map(|i| catalog::CATALOG.iter().find(|e| e.file == i.model.name)).map(|e| family_of(crate::fit_data::row_for(e.id), e.id)).collect();
    let gguf: Vec<Pick> = dl.iter().map(|(e, g)| Pick { id: e.id.to_string(), family: family_of(crate::fit_data::row_for(e.id), e.id), golden: *g, mb: e.size / 1_048_576 }).collect();
    let mlx_have: Vec<String> = mlx_inst.iter().filter_map(|i| crate::catalog_mlx::find(i.id.strip_prefix("mlx/")?)).map(|e| e.arch.to_string()).collect();
    let mlx: Vec<Pick> = mlx_dl.iter().map(|e| Pick { id: e.id.to_string(), family: e.arch.to_string(), golden: false, mb: e.total_size() / 1_048_576 }).collect();
    let (add, missing) = super::steps::bigger::to_add(st, lang);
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
        // the step "fastest settings": without a ticked model it takes the smallest installed one that fits
        "speed": super::steps::speed::plan_json(gpu_available, inst.iter().any(|i| i.fits != "nofit" && i.model.size / 1_048_576 <= super::steps::speed::MAX_MB)),
        // memory, load time, permissions, connections, speech: about 2 minutes, 2 more per memory round (two rounds on macOS) and 1 per speech model
        "checks": { "est_minutes": 7 + 3 * if b.os == "macos" { 2 } else { 1 } + whispers + voices, "whisper": whispers, "voices": voices },
        // the small tasks of the agent on one of the tested models
        "tasks": { "est_minutes": super::steps::tasks::EST_MINUTES },
        // offered, never ticked: what no machine of the project could run and the memory of this one allows
        "bigger": bigger,
        "everything": { "download": everything(&gguf, &have, budget * 2 / 3, 8), "mlx_download": everything(&mlx, &mlx_have, budget / 3, 3), "add": super::steps::bigger::json_of(&add), "missing": missing },
        "current_model": current,
        "est_minutes": { "base": 2, "per_model": 4, "llama": 8, "gpu": 25 },
        "running": running,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The folders the owner waits for are in the catalog and stay in the list when smaller ones would fill it.
    #[test]
    fn a71_helpme_the_wanted_mlx_folders_are_offered() {
        let all: Vec<_> = crate::catalog_mlx::MLX_CATALOG.iter().collect();
        assert!(all.len() > MLX_LIST_MAX);
        let v = cut_mlx(all);
        assert_eq!(v.len(), MLX_LIST_MAX);
        for id in MLX_WANTED {
            assert!(v.iter().any(|e| e.id == *id), "{id}");
        }
        assert!(v.windows(2).all(|w| w[0].total_size() <= w[1].total_size()));
    }

    #[test]
    fn everything_takes_one_of_each_family_first_and_keeps_the_budget() {
        let p = |id: &str, family: &str, golden: bool, mb: u64| Pick { id: id.into(), family: family.into(), golden, mb };
        let c = [p("a1", "a", true, 400), p("a2", "a", true, 900), p("b1", "b", true, 1000), p("c0", "c", false, 300), p("d9", "d", false, 9000)];
        assert_eq!(everything(&c, &[], 3000, 8), ["a1", "b1", "c0", "a2"]);
        assert_eq!(everything(&c, &[], 1800, 8), ["a1", "b1", "c0"], "a second model of a family only with what is left");
        assert_eq!(everything(&c, &["a".into()], 1500, 8), ["b1", "c0"], "a family the computer has already is not downloaded first");
        assert_eq!(everything(&c, &[], 99_000, 2), ["a1", "b1"]);
        assert!(everything(&c, &[], 0, 8).is_empty());
    }
}
