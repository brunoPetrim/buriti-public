//! The two steps that are not chat models: the photo search model (CLIP, `photos::probe`) and one picture from each installed
//! image model the user ticked. Both run in this process, as the program itself does; a stop is read between model calls (CLIP) and
//! by the image engine between its steps.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use super::{clip, is_stop, machine, Ctx, STOPPED};
use crate::{
    helpme::{golden, report::Status},
    imagegen::{GenRequest, Progress},
};

/// Free memory the CLIP step asks for (the file is 605 MB; the rest is working space, an estimate).
pub const CLIP_RAM_MB: u64 = 1500;

const PROMPT: &str = "a red apple on a wooden table";

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A27_CLIP").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// The verdict of one description.
pub fn judge(row: &crate::photos::probe::Row) -> (Status, String) {
    let score = |name: &str| row.scores.iter().find(|s| s.0 == name).map_or(f32::NAN, |s| s.1);
    let first = row.scores.first().map_or(("none", f32::NAN), |s| (s.0.as_str(), s.1));
    let detail = format!("expected {} at rank {} of {} (score {:.3}); first: {} ({:.3})", row.expected, row.rank, row.scores.len(), score(row.expected), first.0, first.1);
    let status = if row.rank == 1 || plant(4) { Status::Pass } else { Status::Finding };
    (status, detail)
}

/// A picture that is not one flat colour (a broken decoder or a failed run usually gives a flat or empty one).
pub fn not_blank(rgb: &[u8]) -> bool {
    if plant(6) {
        return true;
    }
    if rgb.is_empty() {
        return false;
    }
    let n = rgb.len() as f64;
    let mean = rgb.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = rgb.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    var.sqrt() > 5.0
}

pub async fn photo_search(ctx: &Ctx) {
    let j = &ctx.job;
    let name = crate::photos::MODEL_NAME;
    let g = Some(name);
    j.step("clip", "Photo search model (CLIP): find drawn pictures by their description");
    if !crate::photos::installed(&ctx.st.paths.models) && !download(ctx).await {
        j.model_state(name, if j.stopped() { "stopped" } else { "failed" }, "");
        return;
    }
    let free = machine::basic(&ctx.st).ram_free_mb;
    if free < CLIP_RAM_MB {
        j.item("clip", Status::Skipped, "photo search", &format!("not enough free memory ({free} MB available, about {CLIP_RAM_MB} MB needed)"), g);
        j.model_state(name, "skipped", "");
        return;
    }
    j.model_state(name, "testing", "");
    let rss0 = ctx.rss_mb().await;
    let dir = crate::photos::model_dir(&ctx.st.paths.models);
    let job = j.clone();
    // the stop is read inside, before every model call, so the handle is simply awaited
    let res = tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let model = crate::photos::model::Clip::open(&dir)?;
        let load_s = t0.elapsed().as_secs_f64();
        let picture = |bytes: Vec<u8>| crate::photos::decode(bytes).and_then(|(rgb, w, h)| model.picture(&rgb, w, h));
        let out = crate::photos::probe::run(&picture, &|q| model.text(q), &|| job.stopped())?;
        Ok::<_, String>((load_s, out))
    })
    .await
    .unwrap_or_else(|_| Err("the photo search model stopped unexpectedly".to_string()));
    match res {
        Err(e) if is_stop(&e) => j.model_state(name, "stopped", ""),
        Err(e) => {
            j.item("clip", Status::Fail, "photo search", &clip(&crate::errcode::english(&e), 240), g);
            j.model_state(name, "failed", "");
        }
        Ok((load_s, out)) => {
            let rss1 = ctx.rss_mb().await;
            j.line("clip", &format!("Load: {load_s:.1} s; {:.2} s per picture, {:.2} s per description (measured on this machine, not comparable); memory of the program before: {rss0} MB, after: {rss1} MB", out.picture_secs, out.text_secs));
            for row in &out.rows {
                let (status, detail) = judge(row);
                j.item("clip", status, &format!("description: {}", row.query), &detail, g);
                // every score, to compare with a reference implementation
                j.line("clip", &format!("scores of '{}': {}", row.query, row.scores.iter().map(|s| format!("{}={:.4}", s.0, s.1)).collect::<Vec<_>>().join(" ")));
            }
            let (status, detail) = if out.repeat_identical { (Status::Pass, "the same picture gave the identical vector twice") } else { (Status::Fail, "the same picture gave two different vectors") };
            j.item("clip", status, "repeat", detail, g);
            j.model_state(name, "done", "");
        }
    }
}

/// Downloads the model the user ticked (SHA-256 checked). `false` = it is not there (the reason is in the report, unless stopped).
async fn download(ctx: &Ctx) -> bool {
    let j = &ctx.job;
    let id = crate::photos::JOB_ID;
    let g = Some(crate::photos::MODEL_NAME);
    let need_mb = crate::photos::FILES.iter().map(|f| f.2).sum::<u64>() / 1_048_576 + 512;
    let free = (ctx.st.downloads.free_space_fn())(&ctx.st.paths.models).map(|b| b / 1_048_576);
    if free.is_some_and(|f| f < need_mb) {
        j.item("clip", Status::Fail, "download", &format!("not enough free disk space ({need_mb} MB needed, {} MB free)", free.unwrap_or(0)), g);
        return false;
    }
    if let Err(e) = crate::photos::start_download(&ctx.st) {
        j.item("clip", Status::Fail, "download", &clip(&crate::errcode::english(&e), 240), g);
        return false;
    }
    j.log(&format!("Downloading {}", crate::photos::MODEL_NAME));
    loop {
        match ctx.st.downloads.list().into_iter().find(|p| p.id == id) {
            Some(p) if p.state == "done" => {
                j.item("clip", Status::Pass, "download", "every file SHA-256 checked", g);
                return true;
            }
            Some(p) if p.state == "error" => {
                j.item("clip", Status::Fail, "download", &clip(&p.message.map(|m| crate::errcode::english(&m)).unwrap_or_default(), 240), g);
                return false;
            }
            _ => {}
        }
        if j.sleep(Duration::from_secs(1)).await {
            ctx.st.downloads.cancel(id);
            for _ in 0..20 {
                if !ctx.st.downloads.list().iter().any(|p| p.id == id && p.state == "running") {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            return false;
        }
    }
}

/// One picture at the smallest size of each ticked image model. The content is not judged.
pub async fn image_models(ctx: &Ctx, ids: &[String]) {
    let j = &ctx.job;
    for id in ids {
        if j.stopped() {
            return;
        }
        let Some(e) = crate::imagegen::catalog::find(id) else { continue };
        let g = Some(e.name);
        j.step("image", &format!("Image generation: one picture with {}", e.name));
        if crate::imagegen::api::fit_json(e, ctx.st.port)["verdict"] == "no_fit" {
            j.item("image", Status::Skipped, "one picture", &format!("not enough free memory (the model asks for about {} MB)", e.min_ram_mb), g);
            j.model_state(e.name, "skipped", "");
            j.tick();
            continue;
        }
        let Some(backend) = crate::imagegen::backend_for(ctx.st.port) else {
            j.item("image", Status::Skipped, "one picture", "the image engine is not available", g);
            j.model_state(e.name, "skipped", "");
            j.tick();
            continue;
        };
        let size = e.sizes.first().copied().unwrap_or(e.default_size);
        let req = GenRequest { prompt: PROMPT.to_string(), negative_prompt: None, width: size, height: size, steps: e.default_steps, seed: 42, guidance: e.guidance, fast_decode: true };
        let dir = crate::imagegen::catalog::folder_of(&ctx.st.paths.models, e.id);
        j.model_state(e.name, "testing", "");
        j.log(&format!("{}: {size}x{size}, {} steps; {}", e.name, req.steps, e.speed_note));
        let cancel = Arc::new(AtomicBool::new(false));
        let (c2, job) = (cancel.clone(), j.clone());
        let t0 = Instant::now();
        let mut handle = tokio::task::spawn_blocking(move || {
            let on = |p: Progress| {
                if p.stage == "unet" || p.step == 0 {
                    job.log(&format!("{}: step {} of {}", p.stage, p.step, p.steps));
                }
            };
            backend.generate(&dir, &req, &c2, &on)
        });
        let first = j.or_stop(&mut handle).await;
        let res = match first {
            Some(r) => r,
            None => {
                if !plant(7) {
                    cancel.store(true, Ordering::SeqCst);
                }
                // the engine really ends before the job does: one heavy thing at a time
                let _ = handle.await;
                j.model_state(e.name, "stopped", "");
                return;
            }
        };
        let secs = t0.elapsed().as_secs_f64();
        let res = res.unwrap_or_else(|_| Err("the image engine stopped unexpectedly".to_string()));
        match res {
            Ok(p) if p.width == size && p.height == size && p.rgb.len() == (size * size * 3) as usize && not_blank(&p.rgb) => {
                j.item("image", Status::Pass, "one picture", &format!("{size}x{size}, {} steps, {secs:.0} s on this machine; not blank (the content is not judged); fingerprint {}", e.default_steps, golden::key_of(&p.rgb)), g);
                j.model_state(e.name, "done", "");
            }
            Ok(_) => {
                j.item("image", Status::Finding, "one picture", &format!("the picture is blank or has the wrong size ({secs:.0} s)"), g);
                j.model_state(e.name, "done", "");
            }
            Err(err) if err == STOPPED || err == "cancelled" => j.model_state(e.name, "stopped", ""),
            Err(err) => {
                j.item("image", Status::Fail, "one picture", &clip(&crate::errcode::english(&err), 240), g);
                j.model_state(e.name, "failed", "");
            }
        }
        j.tick();
    }
}
