//! "How slow will it be?" for a model that does NOT fit in memory (A44). Today the memory check says "does not fit" and stops there; this
//! file adds an HONEST figure, with its limits spelled out.
//!
//! Reasoning. A model that does not fit in RAM is read from the disk while it generates (the file is memory-mapped). For every token the
//! weights that are not resident must come from the disk again:
//!   * a DENSE model touches ALL its weights for every token. A scan larger than the RAM leaves almost nothing in the page cache (the pages are
//!     evicted before the next token needs them), so the resident share is taken as 0;
//!   * a MIXTURE OF EXPERTS reads only the experts the router picks: about `n_expert_used / n_expert` of the expert bytes, plus the part that is
//!     not an expert (attention, embeddings, norms), which is small and stays resident (`resident_bytes`).
//!
//! `tokens per second <= disk bytes per second / bytes read per token`. This is an UPPER BOUND set by the disk, NOT a measurement of the model:
//! the processor needs time too (it can only lower the figure), the PROMPT (prefill) is slower because it touches every weight for a whole batch
//! of tokens, and for a MoE the experts that happen to stay in the page cache can make some tokens faster than the bound (the bound counts every
//! expert read as a cold read). The disk speed itself is measured with a short read of the model file (`measure`): the operating system may
//! have the blocks cached already (the file was read a moment ago), which makes the disk look faster than it is; above 3 GB/s the result is
//! flagged `maybe_cached`.
//!
//! No unsafe code, no dependency, nothing runs while a model list is built: only the lazy route `GET /api/fit/speed` calls this.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::errcode::coded;
use crate::server::Shared;

/// Size of one block read by the measurement.
pub const BLOCK: u64 = 1 << 20;
/// Number of blocks the measurement reads at most.
pub const BLOCKS: u64 = 16;
/// Offsets are aligned to this (the page size of the common systems).
pub const ALIGN: u64 = 4096;
/// The whole measurement stops after this long.
pub const BUDGET: Duration = Duration::from_secs(2);
/// A measured disk faster than this (bytes per second) may only be the page cache.
pub const CACHED_ABOVE: f64 = 3.0e9;

/// Test-only defects, read once per process (`BURITI_PLANT_A44_SPEED=<n>`): 1 a dense model is counted as a MoE (a tenth of the bytes),
/// 2 the offsets repeat, 3 the throughput is in MB instead of bytes, 4 the time bound is ignored, 5 `maybe_cached` never set, 6 the resident
/// bytes are not subtracted, 7 the last block may run past the end of the file, 8 a NaN disk speed is accepted.
#[cfg(test)]
fn plant() -> u32 {
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A44_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
#[cfg(not(test))]
#[inline(always)]
fn plant() -> u32 {
    0
}

/// The speed bound of one model on one disk. `tps_upper` is an upper bound from the disk alone, never a measurement of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// at most this many tokens per second (disk bound; the processor can only lower it)
    pub tps_upper: f64,
    /// bytes that must come from the disk for every generated token
    pub bytes_per_token: f64,
    pub disk_bytes_per_s: f64,
    /// the disk speed may have been read from the page cache
    pub maybe_cached: bool,
}

/// `file_bytes`: the weights; `active_fraction`: the share of the NON-resident bytes one token reads (1.0 for a dense model, `n_expert_used /
/// n_expert` for a MoE); `resident_bytes`: weights that stay in RAM and are never read again (0 for a dense model); `disk_bytes_per_s`: the
/// measured read speed. None when there is no usable disk speed or when nothing has to be read per token.
pub fn estimate(file_bytes: u64, active_fraction: f64, resident_bytes: u64, disk_bytes_per_s: f64) -> Option<Estimate> {
    let bad_speed = if plant() == 8 { disk_bytes_per_s <= 0.0 } else { !disk_bytes_per_s.is_finite() || disk_bytes_per_s <= 0.0 };
    if bad_speed || !active_fraction.is_finite() || active_fraction <= 0.0 {
        return None;
    }
    let mut frac = active_fraction.min(1.0);
    if plant() == 1 {
        frac = frac.min(0.1);
    }
    let resident = if plant() == 6 { 0 } else { resident_bytes.min(file_bytes) };
    let bytes_per_token = (file_bytes - resident) as f64 * frac;
    if bytes_per_token <= 0.0 {
        return None;
    }
    let maybe_cached = if plant() == 5 { false } else { disk_bytes_per_s > CACHED_ABOVE };
    Some(Estimate { tps_upper: disk_bytes_per_s / bytes_per_token, bytes_per_token, disk_bytes_per_s, maybe_cached })
}

/// What one disk measurement saw.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    pub bytes_per_s: f64,
    pub bytes_read: u64,
    pub blocks: u32,
    /// the offsets read (for the tests: distinct, aligned, inside the file)
    pub offsets: Vec<u64>,
    /// above 3 GB/s: the operating system may have served it from memory
    pub maybe_cached: bool,
}

/// The offsets of the blocks: `n` distinct, 4 KiB aligned, spread over the file, each block entirely inside it. A file smaller than one block
/// gives a single read from 0 of what exists.
pub fn block_offsets(len: u64) -> Vec<u64> {
    let n = (len / BLOCK).clamp(1, BLOCKS);
    if n == 1 {
        return vec![0];
    }
    // the step is aligned DOWN to 4 KiB and is never below one block (len >= n blocks, so span / (n - 1) >= BLOCK, a multiple of ALIGN): the
    // blocks never overlap, and the last one ends inside the file
    let step = (len - BLOCK) / (n - 1) / ALIGN * ALIGN;
    (0..n)
        .map(|i| {
            let j = if plant() == 2 { i / 2 } else { i };
            if plant() == 7 && i == n - 1 { len - BLOCK / 2 } else { step * j }
        })
        .collect()
}

/// Reads blocks of the file and returns the speed. `budget` bounds the total time (at least one block is always read). Not cached.
pub fn measure_with(path: &Path, budget: Duration) -> Option<Measured> {
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u8; BLOCK as usize];
    let (mut read_total, mut blocks, mut offsets) = (0u64, 0u32, Vec::new());
    let t0 = Instant::now();
    for off in block_offsets(len) {
        if f.seek(SeekFrom::Start(off)).is_err() {
            break;
        }
        let want = (len.saturating_sub(off)).min(BLOCK) as usize;
        let mut got = 0usize;
        while got < want {
            match f.read(&mut buf[got..want]) {
                Ok(0) | Err(_) => break,
                Ok(n) => got += n,
            }
        }
        read_total += got as u64;
        blocks += 1;
        offsets.push(off);
        if got == 0 || (blocks >= 1 && t0.elapsed() >= budget && plant() != 4) {
            break;
        }
    }
    if read_total == 0 {
        return None;
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-6);
    let mut bps = read_total as f64 / secs;
    if plant() == 3 {
        bps /= 1e6;
    }
    let maybe_cached = if plant() == 5 { false } else { bps > CACHED_ABOVE };
    Some(Measured { bytes_per_s: bps, bytes_read: read_total, blocks, offsets, maybe_cached })
}

fn cache() -> &'static Mutex<HashMap<PathBuf, Measured>> {
    static C: OnceLock<Mutex<HashMap<PathBuf, Measured>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// The measurement of a model file, remembered per path for the life of the process (a second click must not read the disk again, and the
/// file is then in the page cache anyway). The result may be too high when the file was read recently (`maybe_cached`).
pub fn measure(path: &Path) -> Option<Measured> {
    if let Some(m) = cache().lock().unwrap_or_else(|e| e.into_inner()).get(path) {
        return Some(m.clone());
    }
    let m = measure_with(path, BUDGET)?;
    cache().lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_path_buf(), m.clone());
    Some(m)
}

/// Bytes per second read from spread-out blocks of the file (cached per path); None when the file cannot be read.
pub fn measure_disk_bytes_per_s(path: &Path) -> Option<f64> {
    measure(path).map(|m| m.bytes_per_s)
}

/// What the header says about the weights: total bytes, the share of the expert bytes one token reads, and the bytes that stay resident.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub file_bytes: u64,
    pub active_fraction: f64,
    pub resident_bytes: u64,
    /// `dense`, `moe` (experts found in the tensor table) or `dense_assumed` (could not tell: counted as dense, the safe side for a bound only
    /// if the model really is dense; for a MoE this then UNDER-states the speed)
    pub basis: &'static str,
}

/// Dense unless the header names experts AND the tensor table has `*_exps*` tensors (the usual GGUF layout). A split model is counted as dense.
pub fn profile_of(path: &Path) -> Option<Profile> {
    let file_bytes = crate::fit::weights_bytes_of(path);
    if file_bytes == 0 {
        return None;
    }
    let dense = |basis| Some(Profile { file_bytes, active_fraction: 1.0, resident_bytes: 0, basis });
    let Ok(g) = crate::native::gguf::Gguf::open_header(path) else { return dense("dense_assumed") };
    let Some(frac) = crate::fit::moe_active_fraction(&g) else { return dense("dense") };
    if !g.shards.is_empty() {
        return dense("dense_assumed");
    }
    let mut offs: Vec<(u64, bool)> = g.tensors.iter().map(|(n, t)| (t.offset as u64, n.contains("_exps"))).collect();
    offs.sort_unstable();
    let flen = std::fs::metadata(path).map(|m| m.len()).unwrap_or(file_bytes);
    let expert: u64 = offs.iter().enumerate().filter(|(_, (_, e))| *e).map(|(i, (o, _))| offs.get(i + 1).map_or(flen, |n| n.0).saturating_sub(*o)).sum();
    if expert == 0 || expert > file_bytes {
        return dense("dense_assumed");
    }
    Some(Profile { file_bytes, active_fraction: frac, resident_bytes: file_bytes - expert, basis: "moe" })
}

#[derive(Deserialize)]
pub struct SpeedQuery {
    pub path: Option<String>,
}

/// `GET /api/fit/speed?path=<absolute .gguf path, or the name of a file of the models folder>` (owner only: it reads a file of the disk).
/// Answers `{tps_upper, disk_mb_s, maybe_cached, basis, bytes_per_token_mb}` or a coded error. The disk read runs off the async threads.
pub async fn handler(State(st): State<Shared>, Query(q): Query<SpeedQuery>) -> Result<Json<Value>, (StatusCode, String)> {
    let name = q.path.unwrap_or_default();
    if name.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, coded("err_fit_speed_no_path", &[], "Say which model file to measure.")));
    }
    let p = PathBuf::from(&name);
    let lower = name.to_ascii_lowercase();
    let path = if p.is_absolute() {
        (!crate::fsafe::is_non_local_spelling(&name) && lower.ends_with(".gguf") && crate::config::is_gguf(&p)).then_some(p)
    } else {
        let q = st.paths.models.join(&name);
        (crate::config::valid_model_name(&name) && lower.ends_with(".gguf") && q.is_file() && crate::config::is_gguf(&q)).then_some(q)
    };
    let Some(path) = path else {
        return Err((StatusCode::NOT_FOUND, coded("err_fit_speed_bad_path", &[], "That is not a model file (.gguf) that exists on this computer.")));
    };
    let out = tokio::task::spawn_blocking(move || {
        let prof = profile_of(&path)?;
        let m = measure(&path)?;
        let est = estimate(prof.file_bytes, prof.active_fraction, prof.resident_bytes, m.bytes_per_s);
        Some((prof, m, est))
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, coded("err_fit_speed_failed", &[], "The speed estimate failed.")))?;
    let Some((prof, m, Some(e))) = out else {
        return Err((StatusCode::SERVICE_UNAVAILABLE, coded("err_fit_speed_no_disk", &[], "The disk speed could not be measured for this file.")));
    };
    Ok(Json(json!({ "tps_upper": e.tps_upper, "disk_mb_s": m.bytes_per_s / 1e6, "maybe_cached": e.maybe_cached || m.maybe_cached, "basis": prof.basis,
        "bytes_per_token_mb": e.bytes_per_token / 1e6 })))
}
