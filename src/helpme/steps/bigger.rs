//! The bigger models no machine of the project could run: offered (never ticked) where the memory that is free now allows, with their size and time.
//! Each one is downloaded, tested like the others, compared with llama.cpp when that is ticked, and deleted again when the person asked for it,
//! before the next one is downloaded: one model in memory and, with the box, one big file on the disk at a time.

use std::time::Duration;

use serde_json::{json, Value};

use super::{clip, extra, llama, memory::plant, mlx, model, Ctx};
use crate::{
    catalog,
    config::Settings,
    helpme::{plan, report::Status, run},
    server::Shared,
};

/// `(key, item of docs/ROADMAP.md that waits for it)`. Only files the own engine tries; a split file is not offered.
pub const LIST: &[(&str, u32)] = &[
    ("gguf:qwen-sea-lion-v5-9b", 67),
    ("gguf:nemotron-bolt-e4b", 67),
    ("gguf:gigachat3.1-10b", 66),
    ("gguf:gemma4-12b", 66),
    ("gguf:deepseek-r1-distill-qwen-14b", 66),
    ("gguf:gpt-oss-20b", 67),
    ("gguf:devstral-small-2-24b", 66),
    ("gguf:gemma4-26b-a4b", 63),
    ("gguf:qwen3.8-27b", 66),
    ("gguf:qwen3-30b-moe", 66),
    ("gguf:laguna-xs-2.1", 66),
    ("gguf:lfm2-8b-a1b", 67),
    ("gguf:lfm2.5-24b-a2b", 67),
    ("gguf:muse-glimmer-1.5-30b", 67),
    ("mlx:qwen2.5-coder-14b-instruct-4bit", 99),
    ("mlx:qwen3-coder-30b-a3b-instruct-4bit", 99),
    ("mlx:qwen2.5-coder-32b-instruct-4bit", 99),
    ("image:flux2-klein-4b", 44),
    ("image:sdxl-lightning-4step", 65),
    ("image:sdxl-turbo", 65),
];

enum Kind {
    Gguf(&'static catalog::CatalogEntry),
    Mlx(&'static crate::catalog_mlx::MlxEntry),
    Image(&'static crate::imagegen::catalog::ImgEntry),
    Whisper(&'static crate::whisper::models::WhisperModel),
    Voice(&'static crate::audiogen_catalog::AudEntry),
}

fn find(key: &str) -> Option<Kind> {
    let (kind, id) = key.split_once(':')?;
    match kind {
        "gguf" => catalog::find(id).map(Kind::Gguf),
        "mlx" => crate::catalog_mlx::find(id).map(Kind::Mlx),
        "image" => crate::imagegen::catalog::find(id).map(Kind::Image),
        "whisper" => crate::whisper::models::find(id).map(Kind::Whisper),
        "voice" => crate::audiogen_catalog::find(id).filter(|e| e.available && !e.files.is_empty()).map(Kind::Voice),
        _ => None,
    }
}

impl Kind {
    fn bytes(&self) -> u64 {
        match self {
            Kind::Gguf(e) => e.size + catalog::mmproj_for(e.id).map_or(0, |m| m.size),
            Kind::Mlx(e) => e.total_size(),
            Kind::Image(e) => e.total_size(),
            Kind::Whisper(e) => e.size,
            Kind::Voice(e) => e.total_size(),
        }
    }
    fn license(&self) -> &'static str {
        match self {
            Kind::Gguf(e) => e.license,
            Kind::Mlx(e) => e.license,
            Kind::Image(e) => e.license,
            Kind::Whisper(_) => "MIT",
            Kind::Voice(e) => e.license,
        }
    }
    /// what the status list of the page calls it
    fn row(&self) -> String {
        match self {
            Kind::Gguf(e) => e.file.to_string(),
            Kind::Mlx(e) => format!("mlx/{}", e.id),
            Kind::Image(e) => e.name.to_string(),
            Kind::Whisper(e) => e.file.to_string(),
            Kind::Voice(e) => e.name.to_string(),
        }
    }
}

/// Apache, MIT and OpenMDW put no limit on the use; every other licence is shown as limited and comes after them.
pub fn limited(license: &str) -> bool {
    let l = license.to_ascii_lowercase();
    let free = matches!(l.as_str(), "apache 2.0" | "apache-2.0" | "mit" | "openmdw 1.1" | "openmdw-1.1") || (l.starts_with("mit (built on qwen") && l.contains("apache 2.0"));
    !free && !plant(5)
}

#[derive(Clone, Debug)]
pub struct Offer {
    pub key: String,
    pub name: String,
    pub size_mb: u64,
    pub license: &'static str,
    pub limited: bool,
    pub fits: String,
    pub est_minutes: u64,
}

/// What this computer can be offered now: not installed, not already in the list of small downloads, and not above the memory that is free.
pub async fn offered(st: &Shared) -> Vec<Offer> {
    let fc = crate::fit_api::context(st, &crate::fit_api::Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let ram_mb = super::machine::basic(st).ram_mb;
    let models = &st.paths.models;
    let mut v = vec![];
    for (key, _) in LIST {
        let Some(k) = find(key) else { continue };
        let (name, verdict) = match &k {
            Kind::Whisper(_) | Kind::Voice(_) => continue, // never in this list
            Kind::Gguf(e) => {
                if catalog::is_installed(models, e) || !catalog::own_engine_tries(e) || catalog::parts_for(e.id).is_some() || plan::battery_candidate(e, ram_mb) {
                    continue;
                }
                (e.name, fc.catalog_json(e, &st.paths)["verdict"].as_str().unwrap_or("unknown").to_string())
            }
            Kind::Mlx(e) => {
                if !crate::helpme::mlx_ok(st.port) || crate::mlx_api::is_installed(models, e) {
                    continue;
                }
                let spec = crate::fit::ModelSpec { weights_bytes: e.weights_size(), companion_bytes: 0, arch: crate::fit_data::row_for_mlx(e.id) };
                (e.name, fc.eval(&spec, &st.paths).to_json()["verdict"].as_str().unwrap_or("unknown").to_string())
            }
            Kind::Image(e) => {
                if crate::imagegen::catalog::is_installed(models, e) || crate::imagegen::backend_for(st.port).is_none() {
                    continue;
                }
                (e.name, crate::imagegen::api::fit_json(e, st.port)["verdict"].as_str().unwrap_or("unknown").to_string())
            }
        };
        // "unknown" is refused too: nobody has measured these files, so without a verdict the memory rule cannot be kept
        if !matches!(verdict.as_str(), "fits" | "tight") {
            continue;
        }
        v.push(Offer {
            key: key.to_string(),
            name: name.to_string(),
            size_mb: k.bytes() / 1_048_576,
            license: k.license(),
            limited: limited(k.license()),
            fits: verdict,
            est_minutes: if matches!(k, Kind::Image(_)) { 30 } else { plan::est_minutes_for(k.bytes()) * 2 },
        });
    }
    v.sort_by(|a, b| a.limited.cmp(&b.limited).then(a.size_mb.cmp(&b.size_mb)));
    v
}

pub fn json_of(list: &[Offer]) -> Value {
    json!(list
        .iter()
        .map(|o| json!({ "id": o.key, "name": o.name, "size_mb": o.size_mb, "license": o.license, "limited": o.limited, "fits": o.fits, "est_minutes": o.est_minutes }))
        .collect::<Vec<_>>())
}

/// Disk the choice needs, in MB: all of them, or only the biggest one when each is deleted after its test.
pub fn disk_mb(keys: &[String], delete: bool) -> u64 {
    let sizes: Vec<u64> = keys.iter().filter_map(|k| find(k)).map(|k| k.bytes() / 1_048_576).collect();
    if delete && !plant(6) {
        sizes.into_iter().max().unwrap_or(0)
    } else if plant(6) {
        0
    } else {
        sizes.into_iter().sum()
    }
}

/// One small model of each kind this computer has none of, for the button "everything": the person installs nothing by hand. A kind that cannot be
/// added (no memory for it) is named in the second list. `lang` is the language of the page (the voice).
pub fn to_add(st: &Shared, lang: &str) -> (Vec<Offer>, Vec<&'static str>) {
    let models = &st.paths.models;
    let (mut v, mut missing) = (vec![], vec![]);
    let mut put = |kind: &'static str, key: Option<String>, minutes: u64| match key.as_deref().and_then(find) {
        Some(k) => {
            let name = match &k {
                Kind::Gguf(e) => e.name.to_string(),
                Kind::Whisper(e) => format!("Whisper {}", e.id),
                _ => k.row(),
            };
            v.push(Offer { key: key.unwrap_or_default(), name, size_mb: k.bytes().div_ceil(1_048_576), license: k.license(), limited: limited(k.license()), fits: "fits".into(), est_minutes: minutes });
        }
        None => missing.push(kind),
    };
    if super::speech::whispers(&st.paths.whisper_models_dir()).is_empty() {
        put("whisper", crate::whisper::models::MODELS.iter().min_by_key(|m| m.size).map(|m| format!("whisper:{}", m.id)), 1);
    }
    if super::speech::voices(models).is_empty() {
        put("voice", super::speech::voice_to_add(lang).map(|e| format!("voice:{}", e.id)), 1);
    }
    if crate::imagegen::backend_for(st.port).is_some() && !crate::imagegen::catalog::all().into_iter().any(|e| crate::imagegen::catalog::is_installed(models, e)) {
        let fits = crate::imagegen::catalog::find(SMALL_IMAGE).filter(|e| crate::imagegen::api::fit_json(e, st.port)["verdict"] != "no_fit");
        put("image", fits.map(|e| format!("image:{}", e.id)), 3);
    }
    if super::embed::installed(models).is_empty() {
        put("embedding", small_embedder().map(|e| format!("gguf:{}", e.id)), 1);
    }
    (v, missing)
}

/// SDXS: one step, and its own decoder is the small one (10 MB).
const SMALL_IMAGE: &str = "sdxs-512-dreamshaper";

/// The smallest embedding model the step `embed` records.
fn small_embedder() -> Option<&'static catalog::CatalogEntry> {
    catalog::CATALOG.iter().filter(|e| e.embedding && !e.decision && !e.translation && !e.rerank && e.native && catalog::parts_for(e.id).is_none()).min_by_key(|e| e.size)
}

/// A key the start request may ask to add: exactly one of the small ones above, whatever the language of the page.
pub fn may_add(key: &str) -> bool {
    match find(key) {
        Some(Kind::Whisper(_) | Kind::Voice(_)) => true,
        Some(Kind::Image(e)) => e.id == SMALL_IMAGE,
        Some(Kind::Gguf(e)) => small_embedder().is_some_and(|s| s.id == e.id),
        _ => false,
    }
}

/// Is it there already? (a model that was there before is never deleted)
pub fn is_there(st: &Shared, key: &str) -> bool {
    find(key).is_some_and(|k| installed(st, &k))
}

/// Downloads the added models (SHA-256 checked by the download code). Failures are reported and the others go on.
pub async fn add_all(ctx: &Ctx) {
    let j = &ctx.job;
    for key in &j.opts.add {
        if j.stopped() {
            return;
        }
        let Some(k) = find(key) else { continue };
        if installed(&ctx.st, &k) {
            continue;
        }
        let section = match &k {
            Kind::Whisper(_) | Kind::Voice(_) => "speech",
            Kind::Image(_) => "image",
            _ => "embed",
        };
        let name = k.row();
        j.step(section, &format!("Downloading {name} ({} MB)", k.bytes().div_ceil(1_048_576)));
        match fetch(ctx, &k).await {
            Ok(()) => j.item(section, Status::Pass, "download", &format!("{} MB, SHA-256 checked", k.bytes().div_ceil(1_048_576)), Some(&name)),
            Err(_) if j.stopped() => return,
            Err(e) => j.item(section, Status::Fail, "download", &clip(&e, 240), Some(&name)),
        }
    }
}

/// Deletes what this battery downloaded. `keys` = the ones that were not there before it. Returns the names deleted and the ones that could not be.
pub fn remove_all(st: &Shared, keys: &[String]) -> (Vec<String>, Vec<String>) {
    let (mut gone, mut failed) = (vec![], vec![]);
    for k in keys.iter().filter_map(|k| find(k)) {
        if !installed(st, &k) {
            continue;
        }
        match remove(st, &k) {
            Ok(()) => gone.push(k.row()),
            Err(e) => failed.push(format!("{} ({})", k.row(), clip(&e, 120))),
        }
    }
    (gone, failed)
}

pub fn row_names(keys: &[String]) -> Vec<String> {
    keys.iter().filter_map(|k| find(k)).map(|k| k.row()).collect()
}

/// `true` = the job was stopped.
pub async fn run(ctx: &Ctx, saved: &Settings) -> bool {
    let j = &ctx.job;
    for key in &j.opts.bigger {
        if j.stopped() {
            return true;
        }
        let Some(k) = find(key) else { continue };
        let name = k.row();
        j.step("bigger", &format!("Bigger model {name}"));
        j.touch("bigger");
        ctx.stop_engine().await;
        let item = LIST.iter().find(|(x, _)| x == key).map_or(0, |x| x.1);
        let need = k.bytes() / 1_048_576 + 2048;
        let free = (ctx.st.downloads.free_space_fn())(&ctx.st.paths.models).map(|b| b / 1_048_576);
        if free.is_some_and(|f| f < need) {
            j.item("bigger", Status::Skipped, &name, &format!("not enough free disk space ({need} MB needed, {} MB free)", free.unwrap_or(0)), None);
            j.model_state(&name, "skipped", "");
            j.tick();
            continue;
        }
        let was_there = installed(&ctx.st, &k);
        let t0 = std::time::Instant::now();
        let said = one(ctx, &k, saved).await;
        if !was_there && j.opts.delete_after {
            ctx.stop_engine().await;
            let gone = remove(&ctx.st, &k);
            j.line("bigger", &format!("{name}: {}", match gone { Ok(()) => "deleted from the disk again, as chosen".to_string(), Err(e) => format!("could NOT be deleted ({}): delete it in the Models tab", clip(&e, 160)) }));
        }
        if j.stopped() {
            j.model_state(&name, "stopped", "");
            return true;
        }
        let (st, detail) = said;
        j.item("bigger", st, &name, &format!("{detail}; {} MB, licence {}, {:.0} minutes in all (download included); question {item} of the roadmap. The details are in the sections above, under the same name", k.bytes() / 1_048_576, k.license(), t0.elapsed().as_secs_f64() / 60.0), None);
        if matches!(k, Kind::Gguf(_)) {
            j.tick(); // the other two count themselves
        }
    }
    j.stopped()
}

async fn one(ctx: &Ctx, k: &Kind, saved: &Settings) -> (Status, String) {
    let j = &ctx.job;
    match k {
        Kind::Gguf(e) => {
            let mut got = vec![];
            run::download_list(ctx, &[e.id.to_string()], &mut got).await;
            j.set_state("running");
            let Some(m) = got.pop() else { return (Status::Fail, "the download failed".to_string()) };
            let o = model::run_model(ctx, &m, false, saved).await;
            j.model_state(&m.name, if o.loaded { "done" } else { "failed" }, &o.verdict);
            let (loaded, verdict, tps) = (o.loaded, o.verdict.clone(), o.gen_tps);
            if loaded && j.opts.llama && !j.stopped() {
                llama::run(ctx, &[(m, o)], saved).await;
            }
            if loaded {
                (Status::Pass, format!("loaded and answered{}{}", if verdict.is_empty() { String::new() } else { format!(" ({verdict})") }, tps.map_or(String::new(), |t| format!(", {t:.1} tokens per second"))))
            } else {
                (Status::Finding, format!("not run: {verdict}"))
            }
        }
        Kind::Mlx(e) => {
            run::download_mlx_list(ctx, &[e.id.to_string()]).await;
            j.set_state("running");
            let id = format!("mlx/{}", e.id);
            let Some(i) = plan::mlx_installed(&ctx.st).await.into_iter().find(|i| i.id == id) else { return (Status::Fail, "the download failed".to_string()) };
            mlx::run(ctx, &[mlx::MlxRef { id: i.id, dir: i.dir, size: i.size, catalog: i.catalog }], saved, &mut false).await;
            (Status::Pass, "tested as an MLX folder".to_string())
        }
        Kind::Whisper(_) | Kind::Voice(_) => (Status::Skipped, "not one of the bigger models".to_string()),
        Kind::Image(e) => {
            j.model_state(e.name, "downloading", "");
            if let Err(why) = fetch(ctx, k).await {
                j.model_state(e.name, "failed", "download failed");
                return (Status::Fail, format!("the download failed: {}", clip(&why, 200)));
            }
            extra::image_models(ctx, &[e.id.to_string()]).await;
            (Status::Pass, "tested as an image model".to_string())
        }
    }
}

fn installed(st: &Shared, k: &Kind) -> bool {
    let models = &st.paths.models;
    match k {
        Kind::Gguf(e) => catalog::is_installed(models, e),
        Kind::Mlx(e) => crate::mlx_api::is_installed(models, e),
        Kind::Image(e) => crate::imagegen::catalog::is_installed(models, e),
        Kind::Whisper(e) => st.paths.whisper_models_dir().join(e.file).is_file(),
        Kind::Voice(e) => crate::audiogen_catalog::is_installed(models, e),
    }
}

/// Deletes only what this battery downloaded: names of the catalog, inside the models folder.
fn remove(st: &Shared, k: &Kind) -> Result<(), String> {
    let models = &st.paths.models;
    let folder = |p: std::path::PathBuf| match std::fs::remove_dir_all(p) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    };
    let file = |p: std::path::PathBuf| match std::fs::remove_file(p) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    };
    match k {
        Kind::Gguf(e) => {
            if catalog::mmproj_for(e.id).is_some() {
                file(models.join(catalog::mmproj_file(e)))?;
            }
            file(models.join(e.file))
        }
        Kind::Mlx(e) => crate::mlx_api::remove_folder(st, e.id).map(|_| ()).map_err(|e| crate::errcode::english(&e)),
        Kind::Image(e) => folder(crate::imagegen::catalog::folder_of(models, e.id)),
        Kind::Whisper(e) => file(st.paths.whisper_models_dir().join(e.file)),
        Kind::Voice(e) => folder(crate::audiogen_catalog::folder_of(models, e.id)),
    }
}

/// One download with the code of its own screen, followed until it ends. Not for MLX folders (`run::download_mlx_list`).
async fn fetch(ctx: &Ctx, k: &Kind) -> Result<(), String> {
    use crate::{audiogen_api as aud, imagegen::api as img};
    let j = &ctx.job;
    j.set_state("downloading");
    let (d, paths, name) = (&ctx.st.downloads, ctx.st.paths.clone(), k.row());
    let need = k.bytes() / 1_048_576 + 512;
    if (d.free_space_fn())(&ctx.st.paths.models).is_some_and(|f| f / 1_048_576 < need) {
        j.set_state("running");
        return Err(format!("not enough free disk space ({need} MB needed)"));
    }
    let (id, started) = match k {
        Kind::Gguf(e) => (e.id.to_string(), d.start_model(paths, e)),
        Kind::Whisper(e) => (format!("whisper:{}", e.id), d.start_whisper_model(paths, e)),
        Kind::Image(e) => (img::job_id(e.id), d.start_folder_root("imagegen", "imagegen", paths, img::job_id(e.id), e.id.to_string(), img::specs_of(e, None), None)),
        Kind::Voice(e) => (aud::job_id(e.id), d.start_folder_root("audiogen", "audiogen", paths, aud::job_id(e.id), e.id.to_string(), aud::specs_of(e, None), None)),
        Kind::Mlx(_) => (String::new(), Err("an MLX folder has its own download".to_string())),
    };
    if let Err(m) = started {
        j.set_state("running");
        return Err(crate::errcode::english(&m));
    }
    let mut last = std::time::Instant::now();
    let res = loop {
        match ctx.st.downloads.list().into_iter().find(|p| p.id == id) {
            Some(p) if p.state == "done" => break Ok(()),
            Some(p) if p.state == "error" => break Err(p.message.map(|m| crate::errcode::english(&m)).unwrap_or_default()),
            Some(p) if last.elapsed() > Duration::from_secs(10) => {
                j.log(&format!("{name}: {} of {} MB", p.done / 1_048_576, p.total / 1_048_576));
                last = std::time::Instant::now();
            }
            _ => {}
        }
        if j.sleep(Duration::from_secs(1)).await {
            ctx.st.downloads.cancel(&id);
            for _ in 0..20 {
                if !ctx.st.downloads.list().iter().any(|p| p.id == id && p.state == "running") {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            break Err(super::STOPPED.to_string());
        }
    };
    j.set_state("running");
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bigger_model_exists_and_is_one_the_engine_tries() {
        for (i, (key, item)) in LIST.iter().enumerate() {
            let k = find(key).unwrap_or_else(|| panic!("{key} is not in a catalog"));
            assert!(k.bytes() > 4 << 30 && *item > 0, "{key}");
            assert!(!LIST[..i].iter().any(|x| x.0 == *key), "{key} twice");
            // without a layout in the table the memory check says "unknown", and an unknown verdict is never offered
            match k {
                Kind::Gguf(e) => assert!(catalog::own_engine_tries(e) && catalog::parts_for(e.id).is_none() && crate::fit_data::row_for(e.id).is_some(), "{key}: it could never be offered"),
                Kind::Mlx(e) => assert!(crate::fit_data::row_for_mlx(e.id).is_some(), "{key}: it could never be offered"),
                Kind::Image(_) => {}
                Kind::Whisper(_) | Kind::Voice(_) => panic!("{key}: not a bigger model"),
            }
        }
    }

    /// What "everything" adds must be small, and nothing else may be asked for with that field.
    #[test]
    fn only_the_small_models_of_a_missing_kind_can_be_added() {
        let e = small_embedder().unwrap();
        let w = crate::whisper::models::MODELS.iter().min_by_key(|m| m.size).unwrap();
        let v = super::super::speech::voice_to_add("pt").unwrap();
        for key in [format!("gguf:{}", e.id), format!("whisper:{}", w.id), format!("voice:{}", v.id), format!("image:{SMALL_IMAGE}")] {
            assert!(may_add(&key), "{key}");
            assert!(find(&key).unwrap().bytes() < 2_000_000_000, "{key} is not small");
        }
        assert!(crate::imagegen::catalog::find(SMALL_IMAGE).unwrap().files.iter().any(|f| f.name.starts_with("vae") && f.size < 20_000_000), "the small decoder");
        for bad in ["gguf:gpt-oss-20b", "image:sdxl-turbo", "mlx:qwen3-0.6b-4bit", "whisper:../x", "voice:", ""] {
            assert!(!may_add(bad), "{bad}");
        }
    }

    /// Fails with plant 5.
    #[test]
    fn a_licence_with_limits_is_marked() {
        for free in ["Apache 2.0", "Apache-2.0", "MIT", "OpenMDW 1.1", "MIT (built on Qwen3, Apache 2.0)"] {
            assert!(!limited(free), "{free}");
        }
        for lim in ["Apache 2.0 + usage policy", "LFM Open License v1.0 (USD 10M revenue cap)", "Gemma Terms of Use", "Stability AI Community License", "MIT + Llama 3.1 Community", "something new"] {
            assert!(limited(lim), "{lim}");
        }
    }

    /// Fails with plant 6.
    #[test]
    fn the_disk_rule_counts_one_file_only_when_each_is_deleted() {
        let keys: Vec<String> = ["gguf:gpt-oss-20b", "gguf:gemma4-26b-a4b"].map(String::from).to_vec();
        let (a, b) = (disk_mb(&keys[..1], false), disk_mb(&keys[1..], false));
        assert!(a > 10_000 && b > a);
        assert_eq!(disk_mb(&keys, false), a + b);
        assert_eq!(disk_mb(&keys, true), b);
        assert_eq!(disk_mb(&[], true), 0);
    }
}
