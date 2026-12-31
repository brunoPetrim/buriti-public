//! What the screen knows of an unfinished run of "Train a tiny model from zero", kept ON DISK in the folder of the run (round a74,
//! the follow-up of DS-8e): `<home>/tinytrain/work/<id>/job.state`. With it a paused run, and a run whose program died, come back
//! after a restart of the program, with their settings and their loss curve, and continue from `checkpoint.bin` of the same folder.
//!
//! **The file.** One header line, `BURITI-TINYTRAIN-RUN <16 hex digits>`, then one JSON object (`Saved`). The hex digits are the
//! FNV-1a hash (64 bits) of the bytes of the JSON. There is no version number and no migration (rule of the project: formats change
//! in place); a file of another shape is simply refused.
//!
//! **Written whole or not at all.** `write` writes `job.state.tmp`, asks the system to put it on the disk (`sync_all`) and renames it
//! over `job.state`. The development laptop has frozen in the middle of writes and files came back with zeroed bytes, so a reader
//! never trusts the file: `decode` checks the header, the hash, the JSON and then every field (`check`). A zeroed, cut or foreign file
//! is an error in plain English, never a panic, and `scan` goes on to the other folders (a damaged file never hides another run).
//!
//! **What is NOT here:** the weights, the optimizer state, the step and the place in the data. Those are in `checkpoint.bin`
//! (`optim.rs`), which has its own checksum and is what the continued run computes from. This file only feeds the screen and tells
//! the program which job to give the child again (text, size, steps, seed, threads).
//!
//! Nothing here ever ran (round a74: written and checked by reading).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::api::{is_active, work_root, SampleView, MAX_POINTS, MAX_SAMPLES, MAX_STEPS, SIZES};

/// The name of the state file inside the folder of a run.
pub(crate) const STATE_FILE: &str = "job.state";
const MAGIC: &str = "BURITI-TINYTRAIN-RUN";
/// A state file is a few tens of kilobytes (600 points of two curves and 6 samples); anything past this is not ours.
const MAX_BYTES: u64 = 4 << 20;

/// Test-only planted defects of the restore after a restart, `BURITI_PLANT_A74_TTRES=<n>` (read once per process); never true
/// outside the tests. Every one makes at least one test of `api_resume_tests` fail:
/// 1 the disk is never looked at (a run is lost on a restart); 2 a run whose program died comes back as running; 3 the hash of the
/// state file is not checked; 4 one damaged state file hides the other runs; 5 the loss curve is not restored; 6 a restored run is
/// started again from zero instead of continuing its checkpoint; 7 nothing is written at a pause; 8 the seed is not restored;
/// 9 a state file is accepted in a folder of another run; 10 a stop of a run that waits after a restart does nothing; 11 the damaged
/// state files are not counted; 12 the step of the checkpoint is ignored (the screen shows steps that will be computed again).
pub(crate) fn res_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("BURITI_PLANT_A74_TTRES").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

/// An unfinished run as it is kept on disk.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub(crate) struct Saved {
    /// the id of the run: the name of its folder (and of the folder of its model)
    pub id: String,
    /// the state when this was written: `starting`, `preparing`, `training`, `exporting` (a child was at work: found again after a
    /// restart, the run was INTERRUPTED), `paused` or `failed`
    pub status: String,
    /// why a paused run waits: `user`, `memory` or `time`
    pub paused_for: Option<String>,
    pub size: String,
    /// the text file, as the full path the run was started with
    pub text: String,
    pub name: String,
    pub seed: u64,
    pub steps: u64,
    pub threads: u64,
    pub step: u64,
    pub loss: Option<f64>,
    pub heldout: Option<f64>,
    pub curve: Vec<(u64, f64)>,
    pub heldout_curve: Vec<(u64, f64)>,
    pub stride: u64,
    pub samples: Vec<SampleView>,
    pub error: Option<String>,
    /// seconds since 1970 when this was written (the newest run is the one shown)
    pub updated: u64,
}

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in b {
        h = (h ^ *x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The bytes of the state file of `s`.
pub(crate) fn encode(s: &Saved) -> Result<Vec<u8>, String> {
    let body = serde_json::to_string(s).map_err(|e| format!("the state of the training could not be written: {e}"))?;
    Ok(format!("{MAGIC} {:016x}\n{body}", fnv(body.as_bytes())).into_bytes())
}

/// The field rules of a state file that has the right hash: the same limits the program itself keeps while a run goes on.
fn check(s: &Saved, folder: &str) -> Result<(), String> {
    let bad = |what: &str| Err(format!("the saved state of a training is not valid ({what})"));
    if !crate::lora_job::valid_id(&s.id) || (s.id != folder && !res_plant(9)) {
        return bad("it belongs to another folder");
    }
    if !SIZES.contains(&s.size.as_str()) {
        return bad("size");
    }
    if !(is_active(&s.status) || matches!(s.status.as_str(), "paused" | "failed" | "interrupted")) {
        return bad("status");
    }
    if s.paused_for.as_deref().is_some_and(|p| !matches!(p, "user" | "memory" | "time")) {
        return bad("pause");
    }
    if !(1..=MAX_STEPS).contains(&s.steps) || s.step > s.steps || s.stride == 0 {
        return bad("steps");
    }
    if s.text.trim().is_empty() || s.text.contains('\0') || s.name.chars().count() > 200 {
        return bad("text");
    }
    for c in [&s.curve, &s.heldout_curve] {
        if c.len() > MAX_POINTS || c.iter().any(|p| p.0 == 0 || p.0 > s.steps || !p.1.is_finite()) || c.windows(2).any(|w| w[1].0 <= w[0].0) {
            return bad("curve");
        }
    }
    if s.loss.is_some_and(|x| !x.is_finite()) || s.heldout.is_some_and(|x| !x.is_finite()) {
        return bad("loss");
    }
    if s.samples.len() > MAX_SAMPLES || s.samples.iter().any(|x| x.step > s.steps) {
        return bad("samples");
    }
    Ok(())
}

/// A run from the bytes of a state file found in the folder named `folder`. Every refusal is an `Err` in plain English.
pub(crate) fn decode(bytes: &[u8], folder: &str) -> Result<Saved, String> {
    let not_ours = || "this file is not the saved state of a training (it is damaged or of another program)".to_string();
    let text = std::str::from_utf8(bytes).map_err(|_| not_ours())?;
    let (head, body) = text.split_once('\n').ok_or_else(not_ours)?;
    let hex = head.strip_prefix(MAGIC).and_then(|h| h.strip_prefix(' ')).ok_or_else(not_ours)?;
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err(not_ours());
    }
    let want = u64::from_str_radix(hex, 16).map_err(|_| not_ours())?;
    if fnv(body.as_bytes()) != want && !res_plant(3) {
        return Err("the saved state of a training is damaged (its checksum does not match)".to_string());
    }
    let s: Saved = serde_json::from_str(body).map_err(|e| format!("the saved state of a training is not readable: {e}"))?;
    check(&s, folder)?;
    Ok(s)
}

pub(crate) fn state_path(work: &Path) -> PathBuf {
    work.join(STATE_FILE)
}

/// Writes the state of a run into its folder `work`: a temporary file, put on the disk, then renamed over the old one. The folder
/// is NOT created: the folder of a run that was stopped and removed must not come back.
pub(crate) fn write(work: &Path, s: &Saved) -> Result<(), String> {
    use std::io::Write;
    let bytes = encode(s)?;
    let tmp = work.join(format!("{STATE_FILE}.tmp"));
    let wrote = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, state_path(work))
    })();
    wrote.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("could not write the state of the training: {e}")
    })
}

/// Reads the state file of the run folder `work` (whose name must be the id inside the file).
pub(crate) fn read(work: &Path) -> Result<Saved, String> {
    let folder = work.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let p = state_path(work);
    let len = std::fs::metadata(&p).map_err(|e| format!("could not read the saved state of a training: {e}"))?.len();
    if len > MAX_BYTES {
        return Err("this file is not the saved state of a training (it is too large)".to_string());
    }
    let bytes = std::fs::read(&p).map_err(|e| format!("could not read the saved state of a training: {e}"))?;
    decode(&bytes, &folder)
}

/// What the work folders of a data folder hold.
#[derive(Debug, Default)]
pub(crate) struct Scan {
    /// the runs with a state file that reads, the newest first
    pub runs: Vec<Saved>,
    /// `(folder name, why)` of the folders whose state file was refused
    pub damaged: Vec<(String, String)>,
}

/// Looks at every folder of `<home>/tinytrain/work`. A folder without a state file is not counted (a run that was killed before its
/// first write, or what an older version left): the next start removes it. Never fails: a folder that cannot be read is left out.
pub(crate) fn scan(home: &Path) -> Scan {
    let mut out = Scan::default();
    let Ok(rd) = std::fs::read_dir(work_root(home)) else { return out };
    for e in rd.filter_map(|e| e.ok()) {
        let dir = e.path();
        if !dir.is_dir() || !state_path(&dir).is_file() {
            continue;
        }
        let name = e.file_name().to_string_lossy().to_string();
        match read(&dir) {
            Ok(s) => out.runs.push(s),
            Err(why) => out.damaged.push((name, why)),
        }
    }
    out.runs.sort_by(|a, b| b.updated.cmp(&a.updated).then_with(|| a.id.cmp(&b.id)));
    out.damaged.sort();
    // planted (4): one damaged file hides every run
    if res_plant(4) && !out.damaged.is_empty() {
        out.runs.clear();
    }
    out
}
