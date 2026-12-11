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
    let http = reqwest::Client::builder().no_proxy().build().unwrap_or_default();
    let ctx = Arc::new(Ctx { st: st.clone(), job: job.clone(), http, key, private, tmp: tmp.clone() });

    job.set_header(vec![
        format!("Buriti version: {}", env!("CARGO_PKG_VERSION")),
        format!("Date (UTC): {}", utc_iso(job.started_unix)),
        format!("Options: installed models {:?}, to download {:?}, llama.cpp comparison {}, GPU tests {}", job.opts.models, job.opts.download, job.opts.llama, job.opts.gpu),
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
    if !job.opts.download.is_empty() {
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
    let mut models: Vec<ModelRef> = j.opts.models.iter().filter_map(|id| inst.iter().find(|i| &i.model.id == id).map(|i| i.model.clone())).collect();
    j.set_models(&models.iter().map(|m| m.name.clone()).chain(j.opts.download.iter().filter_map(|id| crate::catalog::find(id)).map(|e| e.file.to_string())).collect::<Vec<_>>());
    let mut downloaded = vec![];
    download_all(ctx, &mut downloaded).await;
    if j.stopped() {
        return;
    }
    for d in downloaded {
        if !models.iter().any(|m| m.name == d.name) {
            models.push(d);
        }
    }
    models.sort_by_key(|m| m.size);
    j.set_state("running");
    j.progress(0, models.len() as u32 + u32::from(j.opts.gpu) + u32::from(j.opts.llama));
    if models.is_empty() {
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
    if !api_ran {
        j.item("api", Status::Skipped, "local API checks", "no model could be loaded, so the API was not exercised", None);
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
