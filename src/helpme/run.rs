//! The job itself: the order of the steps, the downloads the user ticked, and the clean-up that always runs (stop, failure or end):
//! the engines are stopped, the user's settings are put back (they were only ever changed in memory), the scratch folder is deleted.

use std::{sync::Arc, time::Duration};

use super::{
    job::Job,
    plan,
    report::{utc_iso, Status},
    steps::{self, model::ModelRef, Ctx},
};
use crate::{
    config::Settings,
    server::{active, Shared},
};

const DISK_MARGIN_MB: u64 = 512;

pub async fn run(st: Shared, job: Arc<Job>, private: crate::report::Private) {
    let saved = st.settings.read().await.clone();
    let was_loaded = matches!(active(&st).await.status().await.state, "ready" | "starting" | "sleeping");
    let loaded_name = crate::openai::model_id(&saved);
    let key = st.api_key.read().await.clone();
    let tmp = std::env::temp_dir().join(format!("buriti-helpme-{}", job.id));
    // every request of the battery says so: the run log leaves them out (the battery has its own report)
    let mut labels = reqwest::header::HeaderMap::new();
    labels.insert(reqwest::header::HeaderName::from_static(crate::runlog::CLIENT_HEADER), reqwest::header::HeaderValue::from_static("helpme"));
    let http = reqwest::Client::builder().no_proxy().default_headers(labels).build().unwrap_or_default();
    let ctx = Arc::new(Ctx { st: st.clone(), job: job.clone(), http, key, private, tmp: tmp.clone() });

    job.set_header(vec![
        format!("Buriti version: {}", env!("CARGO_PKG_VERSION")),
        format!("Date (UTC): {}", utc_iso(job.started_unix)),
        format!("Options: installed models {:?}, to download {:?}, llama.cpp comparison {}, GPU tests {}", job.opts.models, job.opts.download, job.opts.llama, job.opts.gpu),
        format!("MLX folders: installed {:?}, to download {:?}", job.opts.mlx, job.opts.mlx_download),
        format!("Photo search model: {}, image models: {:?}, video models: {:?}", job.opts.clip, job.opts.images, job.opts.videos),
    ]);

    let c2 = ctx.clone();
    let s2 = saved.clone();
    let res = tokio::spawn(async move { battery(&c2, &s2).await }).await;

    // ---- always: stop what the job started, give the user's settings back
    ctx.stop_engine().await;
    if !super::plant(2) {
        *st.settings.write().await = saved;
    }
    crate::fallback::clear(&st.engines);
    let _ = std::fs::remove_dir_all(&tmp);
    if was_loaded {
        job.note(&format!("The model you had loaded ({}) was unloaded for the battery and was NOT loaded again: send a message or open the Models tab to load it. Your settings are as they were.", if loaded_name.is_empty() { "unknown" } else { &loaded_name }));
    } else {
        job.note("Your settings are as they were before the battery.");
    }
    if !job.opts.download.is_empty() || !job.opts.mlx_download.is_empty() {
        job.note("The models downloaded for the battery were kept in the models folder: delete them in the Models tab if you do not want them.");
    }
    match res {
        Err(_) => {
            job.set_final("failed: the battery stopped because of an internal error");
            job.set_state("failed");
        }
        Ok(()) if job.stopped() => {
            job.set_final("stopped by the user (the report is partial)");
            job.set_state("stopped");
        }
        Ok(()) => {
            job.set_final("done");
            job.set_state("done");
        }
    }
    job.log("The battery has ended.");
}

/// Downloads the catalog models the user ticked, one at a time (each checked by the download code's SHA-256 test). Failures are reported
/// and the others go on. A stop cancels the running download.
async fn download_all(ctx: &Ctx, out: &mut Vec<ModelRef>) {
    let j = &ctx.job;
    if j.opts.download.is_empty() {
        return;
    }
    j.set_state("downloading");
    j.step("models", "Downloading the models you chose");
    for id in &j.opts.download {
        if j.stopped() {
            return;
        }
        let Some(e) = crate::catalog::find(id) else { continue };
        let g = Some(e.name);
        if crate::catalog::is_installed(&ctx.st.paths.models, e) {
            out.push(from_entry(ctx, e));
            continue;
        }
        let free = (ctx.st.downloads.free_space_fn())(&ctx.st.paths.models).map(|b| b / 1_048_576);
        if free.is_some_and(|f| f < e.size / 1_048_576 + DISK_MARGIN_MB) {
            j.item("models", Status::Fail, "download", &format!("not enough free disk space ({} MB needed, {} MB free)", e.size / 1_048_576 + DISK_MARGIN_MB, free.unwrap_or(0)), g);
            continue;
        }
        j.model_state(e.name, "downloading", "");
        if let Err(err) = ctx.st.downloads.start_model(ctx.st.paths.clone(), e) {
            j.item("models", Status::Fail, "download", &super::steps::clip(&crate::errcode::english(&err), 240), g);
            j.model_state(e.name, "failed", "download failed");
            continue;
        }
        j.log(&format!("Downloading {} ({} MB)", e.name, e.size / 1_048_576));
        let mut last = std::time::Instant::now();
        loop {
            match ctx.st.downloads.list().into_iter().find(|p| p.id == e.id) {
                Some(p) if p.state == "done" => {
                    j.item("models", Status::Pass, "download", &format!("{} MB, SHA-256 checked", e.size / 1_048_576), g);
                    out.push(from_entry(ctx, e));
                    break;
                }
                Some(p) if p.state == "error" => {
                    j.item("models", Status::Fail, "download", &super::steps::clip(&p.message.map(|m| crate::errcode::english(&m)).unwrap_or_default(), 240), g);
                    j.model_state(e.name, "failed", "download failed");
                    break;
                }
                Some(p) => {
                    if last.elapsed() > Duration::from_secs(10) {
                        j.log(&format!("{}: {} of {} MB", e.name, p.done / 1_048_576, p.total / 1_048_576));
                        last = std::time::Instant::now();
                    }
                }
                None => {}
            }
            if j.sleep(Duration::from_secs(1)).await {
                ctx.st.downloads.cancel(e.id);
                // wait (briefly) until the download code has really stopped
                for _ in 0..20 {
                    if !ctx.st.downloads.list().iter().any(|p| p.id == e.id && p.state == "running") {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                return;
            }
        }
    }
}

/// The same for the MLX folders the user ticked (the existing folder download: every file SHA-256 checked, renamed into place only when
/// all are verified). The ids that end installed are tested by `steps::mlx` (the battery looks the folders up again afterwards).
async fn download_mlx(ctx: &Ctx) {
    let j = &ctx.job;
    if j.opts.mlx_download.is_empty() {
        return;
    }
    j.set_state("downloading");
    j.step("mlx", "Downloading the MLX folders you chose");
    for id in &j.opts.mlx_download {
        if j.stopped() {
            return;
        }
        let Some(e) = crate::catalog_mlx::find(id) else { continue };
        let name = format!("mlx/{}", e.id);
        let g = Some(name.as_str());
        if crate::mlx_api::is_installed(&ctx.st.paths.models, e) {
            continue;
        }
        let need_mb = e.total_size() / 1_048_576 + DISK_MARGIN_MB;
        let free = (ctx.st.downloads.free_space_fn())(&ctx.st.paths.models).map(|b| b / 1_048_576);
        if free.is_some_and(|f| f < need_mb) {
            j.item("mlx", Status::Fail, "download", &format!("not enough free disk space ({need_mb} MB needed, {} MB free)", free.unwrap_or(0)), g);
            j.model_state(&name, "failed", "download failed");
            continue;
        }
        j.model_state(&name, "downloading", "");
        let job_id = match crate::mlx_api::start_install(&ctx.st, e) {
            Ok(x) => x,
            Err(err) => {
                j.item("mlx", Status::Fail, "download", &super::steps::clip(&crate::errcode::english(&err), 240), g);
                j.model_state(&name, "failed", "download failed");
                continue;
            }
        };
        j.log(&format!("Downloading {} ({} MB)", e.name, e.total_size() / 1_048_576));
        let mut last = std::time::Instant::now();
        loop {
            match ctx.st.downloads.list().into_iter().find(|p| p.id == job_id) {
                Some(p) if p.state == "done" => {
                    j.item("mlx", Status::Pass, "download", &format!("{} MB, every file SHA-256 checked", e.total_size() / 1_048_576), g);
                    break;
                }
                Some(p) if p.state == "error" => {
                    j.item("mlx", Status::Fail, "download", &super::steps::clip(&p.message.map(|m| crate::errcode::english(&m)).unwrap_or_default(), 240), g);
                    j.model_state(&name, "failed", "download failed");
                    break;
                }
                Some(p) => {
                    if last.elapsed() > Duration::from_secs(10) {
                        j.log(&format!("{}: {} of {} MB", e.name, p.done / 1_048_576, p.total / 1_048_576));
                        last = std::time::Instant::now();
                    }
                }
                None => {}
            }
            if j.sleep(Duration::from_secs(1)).await {
                ctx.st.downloads.cancel(&job_id);
                for _ in 0..20 {
                    if !ctx.st.downloads.list().iter().any(|p| p.id == job_id && p.state == "running") {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                return;
            }
        }
    }
}

/// The rows of the page for the photo search model and the image models.
fn job_extra_names(o: &super::job::Options) -> Vec<String> {
    let mut v: Vec<String> = vec![];
    if o.clip {
        v.push(crate::photos::MODEL_NAME.to_string());
    }
    v.extend(o.images.iter().filter_map(|id| crate::imagegen::catalog::find(id)).map(|e| e.name.to_string()));
    v.extend(o.videos.iter().filter_map(|id| crate::videogen::catalog::find(id)).map(|e| e.name.to_string()));
    v
}

fn from_entry(ctx: &Ctx, e: &'static crate::catalog::CatalogEntry) -> ModelRef {
    ModelRef { id: e.id.to_string(), name: e.file.to_string(), path: ctx.st.paths.models.join(e.file), size: e.size, setting_model: e.file.to_string(), setting_path: String::new(), sha: Some(e.sha256.to_string()) }
}

async fn battery(ctx: &Ctx, saved: &Settings) {
    let j = &ctx.job;
    steps::machine::run(ctx).await;
    if j.stopped() {
        return;
    }

    // the models to test: the installed ones the user ticked, then the downloaded ones, smallest first
    let inst = plan::installed(&ctx.st).await;
    // every installed embedding model gets its vectors recorded (no choice on the page: they are small and already there)
    let embedders = steps::embed::installed(&ctx.st.paths.models);
    let mut models: Vec<ModelRef> = j.opts.models.iter().filter_map(|id| inst.iter().find(|i| &i.model.id == id).map(|i| i.model.clone())).collect();
    j.set_models(
        &models
            .iter()
            .map(|m| m.name.clone())
            .chain(j.opts.download.iter().filter_map(|id| crate::catalog::find(id)).map(|e| e.file.to_string()))
            .chain(j.opts.mlx.iter().cloned())
            .chain(j.opts.mlx_download.iter().map(|id| format!("mlx/{id}")))
            .chain(job_extra_names(&j.opts))
            .chain(embedders.iter().map(|e| e.name.to_string()))
            .collect::<Vec<_>>(),
    );
    let mut downloaded = vec![];
    download_all(ctx, &mut downloaded).await;
    if j.stopped() {
        return;
    }
    download_mlx(ctx).await;
    if j.stopped() {
        return;
    }
    // the MLX folders to test: the ticked installed ones and the ones that ended installed, smallest first
    let want: Vec<String> = j.opts.mlx.iter().cloned().chain(j.opts.mlx_download.iter().map(|id| format!("mlx/{id}"))).collect();
    let mlx_refs: Vec<steps::mlx::MlxRef> = plan::mlx_installed(&ctx.st)
        .await
        .into_iter()
        .filter(|i| want.contains(&i.id))
        .map(|i| steps::mlx::MlxRef { id: i.id, dir: i.dir, size: i.size, catalog: i.catalog })
        .collect();
    for d in downloaded {
        if !models.iter().any(|m| m.name == d.name) {
            models.push(d);
        }
    }
    models.sort_by_key(|m| m.size);
    j.set_state("running");
    j.progress(0, (models.len() + mlx_refs.len() + j.opts.images.len() + j.opts.videos.len() + embedders.len()) as u32 +u32::from(j.opts.clip) + u32::from(j.opts.gpu) + u32::from(j.opts.llama));
    if models.is_empty() && mlx_refs.is_empty() && !j.opts.clip && j.opts.images.is_empty() && j.opts.videos.is_empty() {
        j.item("models", Status::Fail, "models", "no model could be tested (a download failed or the models disappeared)", None);
    }

    // the user's loaded model is unloaded now: one model in memory at a time
    ctx.stop_engine().await;
    let mut done: Vec<(ModelRef, steps::model::Outcome)> = vec![];
    let mut api_ran = false;
    for m in &models {
        if j.stopped() {
            return;
        }
        let o = steps::model::run_model(ctx, m, !api_ran, saved).await;
        if o.loaded {
            api_ran = true;
        }
        if o.stopped || j.stopped() {
            j.model_state(&m.name, "stopped", "");
            return;
        }
        let state = if o.loaded { "done" } else if o.verdict.is_empty() { "failed" } else { "skipped" };
        j.model_state(&m.name, state, &o.verdict);
        done.push((m.clone(), o));
        j.tick();
    }
    if !j.stopped() {
        steps::variants::run(ctx, &done).await;
    }
    if !j.stopped() {
        let mut api_wanted = !api_ran;
        steps::mlx::run(ctx, &mlx_refs, saved, &mut api_wanted).await;
        if !api_wanted {
            api_ran = true;
        }
    }
    if j.stopped() {
        return;
    }
    if !api_ran {
        let why = if mlx_refs.is_empty() { "no model could be loaded, so the API was not exercised" } else { "the API checks run on the first model that loads (a GGUF model, or an MLX folder when there is none); no model loaded, so the API was not exercised" };
        j.item("api", Status::Skipped, "local API checks", why, None);
    }
    if j.opts.clip && !j.stopped() {
        ctx.stop_engine().await; // one model in memory at a time
        steps::extra::photo_search(ctx).await;
        j.tick();
    }
    if !j.opts.images.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        steps::extra::image_models(ctx).await;
    }
    if !j.opts.videos.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        steps::video::run(ctx).await;
    }
    if !embedders.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        steps::embed::run(ctx, &embedders).await;
    }
    if j.opts.gpu && !j.stopped() {
        steps::gpu::run(ctx, &done).await;
        j.tick();
    }
    if j.opts.llama && !j.stopped() {
        steps::llama::run(ctx, &done, saved).await;
        j.tick();
    }
}
