//! The ONE place where the video comparison (`video.rs`) touches `src/videogen/` (agent w4, Create video). Reconciled with what `videogen`
//! really exports (round a23, glue agent g1): names are mapped here, not in `videogen`, except the thin entry points the comparison needs and
//! that live in `videogen/mod.rs` (`run_one`, `backend_available`, `check_prompt`, `notice_read`, `snap_frames`).
//!
//! * the catalog fields are `steps_default`/`steps_max` (not `default_steps`/`max_steps`) and there is no `min_ram_mb`: the memory a clip
//!   needs is `verdict::memory_need_mb` for the default size and frames;
//! * the memory verdict is `api::fit_json(entry, port, size, frames)`, the time verdict `verdict::time_json(entry, size, frames, steps, guidance)`
//!   (`total_s` and `class`);
//! * the stages of `videogen` are `text`, `dit`, `vae`, `write`; the comparison shows `text`, `denoise`, `decode`, `encode`;
//! * the frame count is snapped to 4k+1 inside `videogen::run_one`;
//! * the other direction (in `videogen/api.rs` and `imagegen/api.rs`): Create video and Create image answer busy when
//!   `compare::video::blocks_others(port)`, and the delete route refuses when `compare::video::uses_model(id)`.

use std::{
    path::Path,
    sync::{atomic::AtomicBool, Arc},
};

use axum::http::{HeaderMap, StatusCode};

use super::video::{TimeVerdict, VidHost, VidInfo, VidOut, VidProgress, VidReq, VideoEngine};
use crate::{server::Shared, videogen};

pub fn real_host() -> Arc<dyn VidHost> {
    Arc::new(RealHost)
}

struct RealHost;

struct RealEngine {
    port: u16,
}

/// The stage names of the Compare screen for those of the engine.
fn stage_of(stage: &'static str) -> &'static str {
    if videogen::real::glue_plant(10) {
        return stage;
    }
    match stage {
        "dit" => "denoise",
        "vae" => "decode",
        "write" => "encode",
        other => other,
    }
}

impl VideoEngine for RealEngine {
    fn generate(&self, dir: &Path, req: &VidReq, cancel: &AtomicBool, progress: &dyn Fn(VidProgress)) -> Result<VidOut, String> {
        let r = videogen::VidRequest { prompt: req.prompt.clone(), width: req.width, height: req.height, frames: req.frames, steps: req.steps, seed: req.seed, guidance: req.guidance };
        let on = |p: videogen::Progress| progress(VidProgress { stage: stage_of(p.stage), step: p.step, steps: p.steps });
        let o = videogen::run_one(self.port, dir, &r, cancel, &on)?;
        Ok(VidOut { bytes: o.bytes, mime: o.mime.to_string(), frames: o.frames, fps: o.fps, width: o.width, height: o.height })
    }
}

/// The memory the default clip of a model needs, in MiB.
fn ram_mb_of(e: &videogen::catalog::VidEntry) -> u64 {
    let (w, h) = videogen::catalog::parse_size(e.default_size).unwrap_or((0, 0));
    videogen::verdict::memory_need_mb(e, w, h, e.frames_default)
}

fn sizes_of(e: &videogen::catalog::VidEntry) -> Vec<(u32, u32)> {
    e.sizes.iter().filter_map(|s| super::video::parse_size(s)).collect()
}

impl VidHost for RealHost {
    fn installed(&self, st: &Shared) -> Vec<VidInfo> {
        videogen::catalog::all()
            .into_iter()
            .filter(|e| videogen::catalog::is_installed(&st.paths.models, e))
            .map(|e| VidInfo {
                id: e.id.to_string(),
                name: e.name.to_string(),
                dir: videogen::catalog::folder_of(&st.paths.models, e.id),
                sizes: sizes_of(e),
                default_size: super::video::parse_size(e.default_size).unwrap_or((0, 0)),
                fps: e.fps,
                frames_default: e.frames_default,
                frames_max: e.frames_max,
                steps: e.steps_default,
                max_steps: e.steps_max,
                guidance: e.guidance,
                experimental: e.experimental,
                ram_mb: ram_mb_of(e),
                fit: videogen::api::fit_json(e, st.port, e.default_size, e.frames_default),
            })
            .collect()
    }

    fn engine(&self, port: u16) -> Option<Arc<dyn VideoEngine>> {
        if videogen::backend_available(port) {
            Some(Arc::new(RealEngine { port }))
        } else {
            None
        }
    }

    fn notice_read(&self, st: &Shared, headers: &HeaderMap) -> bool {
        videogen::notice_read(st, headers)
    }

    fn check_prompt(&self, prompt: &str) -> Result<String, (StatusCode, String)> {
        videogen::check_prompt(prompt)
    }

    fn ram_check(&self, st: &Shared, info: &VidInfo) -> Result<(), String> {
        let Some(e) = videogen::catalog::all().into_iter().find(|e| e.id == info.id) else { return Ok(()) };
        let f = videogen::api::fit_json(e, st.port, e.default_size, e.frames_default);
        if f["verdict"] == "no_fit" {
            let (n, a) = (crate::fit::fmt_mb(info.ram_mb as f64), crate::fit::fmt_mb(f["available_mb"].as_u64().unwrap_or(0) as f64));
            return Err(crate::errcode::coded("err_cmp_vid_ram", &[info.name.as_str(), n.as_str(), a.as_str()], format!("Not enough free memory for {}: it needs about {n} and {a} can be used now. Close other programs and try again.", info.name)));
        }
        Ok(())
    }

    fn time_verdict(&self, _st: &Shared, info: &VidInfo, width: u32, height: u32, frames: u32, steps: u32) -> TimeVerdict {
        let Some(e) = videogen::catalog::all().into_iter().find(|e| e.id == info.id) else { return TimeVerdict { seconds: None, verdict: "unknown".into() } };
        let j = videogen::verdict::time_json(e, &format!("{width}x{height}"), videogen::snap_frames(frames, e.arch.frames_per_latent, e.frames_max), steps, e.guidance);
        TimeVerdict { seconds: j["total_s"].as_u64(), verdict: j["class"].as_str().unwrap_or("unknown").to_string() }
    }

    fn create_busy(&self, port: u16) -> bool {
        videogen::api::is_busy(port)
    }

    fn random_seed(&self) -> u64 {
        crate::imagegen::api::random_seed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches `BURITI_PLANT_A23_GLUE=10` (the stage names of the engine reach the Compare screen unchanged).
    #[test]
    fn the_engine_stages_are_named_as_the_compare_screen_expects() {
        assert_eq!(stage_of("text"), "text");
        assert_eq!(stage_of("dit"), "denoise");
        assert_eq!(stage_of("vae"), "decode");
        assert_eq!(stage_of("write"), "encode");
        assert_eq!(stage_of("other"), "other");
    }

    #[test]
    fn the_catalog_rows_become_comparison_info_with_real_numbers() {
        let e = videogen::catalog::find("wan2.2-ti2v-5b").unwrap();
        let ram = ram_mb_of(e);
        assert!(ram > 3_000 && ram < 8_000, "{ram}");
        let sizes = sizes_of(e);
        assert_eq!(sizes.len(), e.sizes.len());
        assert!(sizes.contains(&(480, 256)) && sizes.contains(&(832, 480)));
        assert!(e.steps_max >= e.steps_default && e.frames_max >= e.frames_default);
    }
}
