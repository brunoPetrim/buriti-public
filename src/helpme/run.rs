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
        format!("Options: installed models {:?}, to download {:?}, llama.cpp comparison {}, GPU tests {}, fastest settings {}", job.opts.models, job.opts.download, job.opts.llama, job.opts.gpu, job.opts.speed),
        format!("MLX folders: installed {:?}, to download {:?}", job.opts.mlx, job.opts.mlx_download),
        format!("Photo search model: {}, image models: {:?}, video models: {:?}", job.opts.clip, job.opts.images, job.opts.videos),
        format!("Extra checks: {}, small tasks with files: {}, bigger models: {:?}{}", job.opts.checks, job.opts.tasks, job.opts.bigger, if job.opts.delete_after { "; what this battery downloads is deleted after the tests" } else { "" }),
        format!("Added because no model of that kind was installed: {:?}", job.opts.add),
    ]);

    // what is not there yet: only these may be deleted at the end
    let fetched: Vec<String> = job.opts.download.iter().map(|i| format!("gguf:{i}")).chain(job.opts.mlx_download.iter().map(|i| format!("mlx:{i}"))).chain(job.opts.add.iter().cloned()).chain(job.opts.bigger.iter().cloned()).filter(|k| !steps::bigger::is_there(&st, k)).collect();

    let clip_fetched = job.opts.clip && !crate::photos::installed(&st.paths.models);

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
    if job.opts.delete_after {
        ctx.st.whisper.stop().await; // it may hold its file open
        let (mut gone, mut failed) = steps::bigger::remove_all(&st, &fetched);
        if clip_fetched && crate::photos::installed(&st.paths.models) {
            match std::fs::remove_dir_all(crate::photos::model_dir(&st.paths.models)) {
                Ok(()) => gone.push(crate::photos::MODEL_NAME.to_string()),
                Err(e) => failed.push(format!("{} ({})", crate::photos::MODEL_NAME, steps::clip(&e.to_string(), 120))),
            }
        }
        if !gone.is_empty() {
            job.note(&format!("Deleted again, as chosen: {}.", gone.join(", ")));
        }
        if !failed.is_empty() {
            job.note(&format!("Could NOT be deleted: {}. Delete them in the Models tab.", failed.join(", ")));
        }
    } else if !fetched.is_empty() || clip_fetched {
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
pub async fn download_list(ctx: &Ctx, ids: &[String], out: &mut Vec<ModelRef>) {
    let j = &ctx.job;
    if ids.is_empty() {
        return;
    }
    j.set_state("downloading");
    j.step("models", "Downloading the models you chose");
    for id in ids {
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
pub async fn download_mlx_list(ctx: &Ctx, ids: &[String]) {
    let j = &ctx.job;
    if ids.is_empty() {
        return;
    }
    j.set_state("downloading");
    j.step("mlx", "Downloading the MLX folders you chose");
    for id in ids {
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
fn job_extra_names(o: &super::job::Options, images: &[String]) -> Vec<String> {
    let mut v: Vec<String> = vec![];
    if o.clip {
        v.push(crate::photos::MODEL_NAME.to_string());
    }
    v.extend(images.iter().filter_map(|id| crate::imagegen::catalog::find(id)).map(|e| e.name.to_string()));
    v.extend(o.videos.iter().filter_map(|id| crate::videogen::catalog::find(id)).map(|e| e.name.to_string()));
    v
}

fn from_entry(ctx: &Ctx, e: &'static crate::catalog::CatalogEntry) -> ModelRef {
    ModelRef { id: e.id.to_string(), name: e.file.to_string(), path: ctx.st.paths.models.join(e.file), size: e.size, setting_model: e.file.to_string(), setting_path: String::new(), sha: Some(e.sha256.to_string()) }
}

/// A part of the battery with the readings of the computer before, during and after it.
async fn watched<T>(ctx: &Ctx, name: &str, part: impl std::future::Future<Output = T>) -> T {
    let j = &ctx.job;
    if let Some(l) = crate::health::battery_before().await {
        j.line("health", &format!("{name}, before: {l}"));
    }
    let r = part.await;
    if let Some((during, after)) = crate::health::battery_after().await {
        j.line("health", &format!("{name}, while it worked: {during}"));
        j.line("health", &format!("{name}, after: {after}"));
    }
    r
}

async fn battery(ctx: &Ctx, saved: &Settings) {
    let j = &ctx.job;
    steps::machine::run(ctx).await;
    for l in crate::health::battery_facts().await {
        j.line("health", &l);
    }
    if j.stopped() {
        return;
    }

    // one small model of each kind that was missing: they are then tested like the installed ones
    steps::bigger::add_all(ctx).await;
    if j.stopped() {
        return;
    }
    let mut images = j.opts.images.clone();
    images.extend(j.opts.add.iter().filter(|k| steps::bigger::is_there(&ctx.st, k)).filter_map(|k| k.strip_prefix("image:")).map(str::to_string));

    // the models to test: the installed ones the user ticked, then the downloaded ones, smallest first
    let inst = plan::installed(&ctx.st).await;
    // every installed embedding model gets its vectors recorded (no choice on the page: they are small and already there)
    let embedders = steps::embed::installed(&ctx.st.paths.models);
    let mut models: Vec<ModelRef> = j.opts.models.iter().filter_map(|id| inst.iter().find(|i| &i.model.id == id).map(|i| i.model.clone())).collect();
    j.set_models(
        &models
            .iter()
            .map(|m| m.name.clone())
            .chain(j.opts.download.iter().filter_map(|id| crate::catalog::find(id)).filter(|e| !steps::translate::is_one(e)).map(|e| e.file.to_string()))
            .chain(j.opts.mlx.iter().cloned())
            .chain(j.opts.mlx_download.iter().map(|id| format!("mlx/{id}")))
            .chain(job_extra_names(&j.opts, &images))
            .chain(embedders.iter().map(|e| e.name.to_string()))
            .chain(steps::bigger::row_names(&j.opts.bigger))
            // the translation models: the installed ones (tested like the embedders) and the ones chosen for download
            .chain(crate::catalog::CATALOG.iter().filter(|e| steps::translate::is_one(e) && (crate::catalog::is_installed(&ctx.st.paths.models, e) || j.opts.download.iter().any(|d| d == e.id))).map(|e| e.name.to_string()))
            .chain(steps::translate::opus(&ctx.st.paths.models).iter().map(|x| x.name.to_string()))
            .collect::<Vec<_>>(),
    );
    let mut downloaded = vec![];
    download_list(ctx, &j.opts.download, &mut downloaded).await;
    // they cannot chat: never in the list of chat models
    downloaded.retain(|d| !crate::catalog::find(&d.id).is_some_and(steps::translate::is_one));
    let translators = steps::translate::installed(&ctx.st.paths.models);
    if j.stopped() {
        return;
    }
    download_mlx_list(ctx, &j.opts.mlx_download).await;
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
    j.progress(0, (models.len() + mlx_refs.len() + images.len() + j.opts.videos.len() + embedders.len() + translators.len()) as u32 + u32::from(j.opts.clip) + u32::from(j.opts.gpu) + u32::from(j.opts.llama) + u32::from(j.opts.speed) + u32::from(j.opts.tasks) + 4 * u32::from(j.opts.checks) + j.opts.bigger.len() as u32);
    if models.is_empty() && mlx_refs.is_empty() && !j.opts.clip && images.is_empty() && j.opts.add.is_empty() && j.opts.videos.is_empty() && translators.is_empty() && !j.opts.speed && j.opts.bigger.is_empty() {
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
        let o = watched(ctx, &m.name, steps::model::run_model(ctx, m, !api_ran, saved)).await;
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
        if mlx_refs.is_empty() {
            steps::mlx::run(ctx, &mlx_refs, saved, &mut api_wanted).await;
        } else {
            watched(ctx, "MLX folders", steps::mlx::run(ctx, &mlx_refs, saved, &mut api_wanted)).await;
        }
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
    if !images.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        watched(ctx, "image models", steps::extra::image_models(ctx, &images)).await;
    }
    if !j.opts.videos.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        watched(ctx, "video models", steps::video::run(ctx)).await;
    }
    if !embedders.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        steps::embed::run(ctx, &embedders).await;
    }
    if !translators.is_empty() && !j.stopped() {
        ctx.stop_engine().await;
        steps::translate::run(ctx, &translators).await;
    }
    if j.opts.checks {
        // short ones first; each leaves its result on disk before the next begins
        steps::checks::files(ctx).await;
        j.tick();
        if !j.stopped() {
            steps::checks::net(ctx).await;
            j.tick();
        }
        if !j.stopped() {
            steps::speech::run(ctx).await;
            j.tick();
        }
        if !j.stopped() {
            let small = done.iter().filter(|(m, o)| o.loaded && m.size / 1_048_576 <= steps::speed::MAX_MB).min_by_key(|(m, _)| m.size).map(|(m, _)| m);
            steps::memory::run(ctx, small).await;
            j.tick();
        }
        if !j.stopped() {
            let tested: Vec<_> = done.iter().filter(|(m, o)| o.loaded && m.size / 1_048_576 <= steps::speed::MAX_MB).map(|(m, _)| m).collect();
            steps::train::run(ctx, &tested).await;
            j.tick();
        }
    }
    if j.opts.tasks && !j.stopped() {
        steps::tasks::run(ctx, &done, saved).await;
        j.tick();
    }
    if j.opts.gpu && !j.stopped() {
        steps::gpu::run(ctx, &done).await;
        j.tick();
    }
    if j.opts.llama && !j.stopped() {
        steps::llama::run(ctx, &done, saved).await;
        j.tick();
    }
    // last: it heats the computer, and the steps above should not be measured on a hot one
    if j.opts.speed && !j.stopped() {
        steps::speed::run(ctx, &done, saved).await;
        j.tick();
    }
    // the longest and riskiest step: everything above is already in the saved report
    if !j.opts.bigger.is_empty() && !j.stopped() {
        steps::bigger::run(ctx, saved).await;
    }
}
