//! Importance matrix (imatrix) made by Buriti itself (round a33, owner request item 3).
//!
//! An importance matrix says, for every weight tensor, how large the activations that multiply each INPUT COLUMN usually are
//! (the sum of their squares over a calibration text). The own quantizer (`crate::quantize`) uses it to spend its bits where the
//! model is sensitive, which matters most for the low-bit formats (Q2_K, Q3_K, IQ4_NL). The format is the one of llama.cpp's
//! `llama-imatrix` (GGUF, `<tensor>.in_sum2` and `<tensor>.counts`), written by `crate::quantize::imatrix::write_gguf`.
//!
//! Pieces:
//! - `collect`: the hook of the own engine (a global collector; one relaxed atomic load when none is installed) and the sums;
//! - `run`: the calibration runner (tokenize, cut into blocks of `ctx` tokens, plain forward pass, write the file);
//! - `child`: the runner in a CHILD PROCESS (`--imatrix-child`, the pattern of `lora_child.rs`): a crash of the model code ends the
//!   child only; the parent reports it as a coded error and the app stays up;
//! - `job`: the progress in the downloads list (kind `imatrix`, id `imatrix:<output name>`), one job at a time (loaded as a child
//!   module of `download` so that it can use the private job table);
//! - `api`: the routes `GET /api/imatrix`, `POST /api/imatrix/start|cancel|delete`.
//!
//! The files live in `<data>/imatrix/<model stem>[-<n>].imatrix.gguf`, each with a small `<name>.meta.json` next to it (model,
//! blocks, dataset, time) so that the list does not have to read a whole matrix.
//!
//! Method (llama.cpp `tools/imatrix/imatrix.cpp`, tag b13526, MIT, read as a reference only; nothing is copied): the text is tokenized
//! once, cut into blocks of `ctx` tokens, the first token of each block is replaced by BOS when the model adds one, every block is
//! run from position 0 with an empty cache, and EVERY row (not only the second half of the block) is recorded. Deviations from
//! llama.cpp, all deliberate: rows are recorded even when a batch has fewer than 16 of them; non-finite rows are skipped and not
//! counted instead of aborting; the sums are accumulated in f64 and written as f32; the router (`ffn_gate_inp`) is not recorded
//! (the quantizer never quantizes it); an architecture whose forward pass has its own code (Qwen3.5, Gemma 4, DeepSeek, gpt-oss,
//! StarCoder2, Laguna, Ling, GLM, Qwen3.8) is refused with `err_imatrix_engine`.
//!
//! Planted bugs: `BURITI_PLANT_A33_IMATRIX=<n>`, test builds only (see the table in `tools/plants.js`).

use std::path::PathBuf;

use serde::Serialize;

use crate::{config::Paths, errcode::coded};

pub mod api;
pub mod child;
pub mod collect;
pub mod run;

#[cfg(test)]
mod api_tests;
#[cfg(test)]
mod collect_tests;
#[cfg(test)]
mod run_tests;
#[cfg(test)]
mod tests;

/// The calibration text that ships with Buriti (original text: English, Portuguese and Spanish prose, code, JSON, tables).
pub const CALIB_TEXT: &str = include_str!("calib.txt");

/// Defaults of the screen and the CLI.
pub const DEFAULT_CHUNKS: u32 = 40;
pub const DEFAULT_CTX: u32 = 512;
pub const MAX_CHUNKS: u32 = 400;
pub const MIN_CTX: u32 = 64;
pub const MAX_CTX: u32 = 2048;

/// The suffix of every importance matrix file.
pub const SUFFIX: &str = ".imatrix.gguf";
/// The largest user text accepted (bytes).
pub const MAX_TEXT_BYTES: u64 = 64 << 20;

/// Tests that install the global collector, or that need none installed, hold this lock: the hook is one per process.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A planted bug of this feature (`BURITI_PLANT_A33_IMATRIX=<n>`, only in test builds).
pub fn plant(n: u32) -> bool {
    plant_id() == n
}

/// The id of the planted bug that is switched on (0 = none). Always 0 outside test builds.
#[inline]
pub fn plant_id() -> u32 {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A33_IMATRIX").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0)
    }
    #[cfg(not(test))]
    {
        0
    }
}

/// `<data>/imatrix`, created on demand.
pub fn dir(paths: &Paths) -> PathBuf {
    let d = paths.home.join("imatrix");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Is this a file name of the importance matrices folder: one path component, no `..`, no drive letter, ends with [`SUFFIX`]?
pub fn valid_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    !name.is_empty()
        && name.len() <= 200
        && low.ends_with(SUFFIX)
        && low.len() > SUFFIX.len()
        && (plant(18) || !name.contains(['/', '\\', ':', '\0']))
        && (plant(18) || !name.contains(".."))
        && name.chars().all(|c| !c.is_control())
        && name.trim() == name
}

/// The path of an importance matrix by its file name: the name is validated (no separators, no `..`) and the file must exist.
pub fn path_of(paths: &Paths, name: &str) -> Result<PathBuf, String> {
    if !valid_name(name) {
        return Err(coded("err_imatrix_name", &[], "Invalid importance matrix name."));
    }
    let p = dir(paths).join(name);
    if !p.is_file() {
        return Err(coded("err_imatrix_missing", &[name], format!("Importance matrix not found: {name}")));
    }
    Ok(p)
}

/// One importance matrix of the folder, as the list shows it.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    /// the model file it was made for ("" when unknown, for example a file put in the folder by hand)
    pub model: String,
    pub bytes: u64,
    pub chunks: u32,
    pub dataset: String,
    /// unix seconds
    pub created: u64,
}

/// The record next to a matrix (`<name>.meta.json`).
pub fn meta_path(matrix: &std::path::Path) -> PathBuf {
    let mut s = matrix.as_os_str().to_os_string();
    s.push(".meta.json");
    PathBuf::from(s)
}

/// Writes the record of a finished matrix.
pub fn write_meta(matrix: &std::path::Path, model: &str, chunks: u32, dataset: &str, ctx: u32, tokens: u64) -> Result<(), String> {
    let v = serde_json::json!({ "model": model, "chunks": chunks, "dataset": dataset, "ctx": ctx, "tokens": tokens, "created": crate::history::now() });
    std::fs::write(meta_path(matrix), v.to_string()).map_err(|e| coded("err_imatrix_io", &[&e.to_string()], format!("Could not read or write the importance matrix file: {e}")))
}

/// All the matrices of the folder, newest first.
pub fn list(paths: &Paths) -> Vec<Item> {
    let d = dir(paths);
    let Ok(rd) = std::fs::read_dir(&d) else { return Vec::new() };
    let mut out = Vec::new();
    for e in rd.filter_map(|e| e.ok()) {
        let name = e.file_name().to_string_lossy().to_string();
        if !valid_name(&name) || !e.path().is_file() {
            continue;
        }
        let md = e.metadata().ok();
        let bytes = md.as_ref().map(|m| m.len()).unwrap_or(0);
        let mtime = md.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        let meta: serde_json::Value = std::fs::read(meta_path(&e.path())).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(serde_json::Value::Null);
        out.push(Item {
            name,
            model: meta["model"].as_str().unwrap_or("").to_string(),
            bytes,
            chunks: meta["chunks"].as_u64().unwrap_or(0).min(u32::MAX as u64) as u32,
            dataset: meta["dataset"].as_str().unwrap_or("").to_string(),
            created: meta["created"].as_u64().unwrap_or(mtime),
        });
    }
    out.sort_by(|a, b| b.created.cmp(&a.created).then(a.name.cmp(&b.name)));
    out
}

/// Deletes a matrix and its record.
pub fn delete(paths: &Paths, name: &str) -> Result<(), String> {
    let p = path_of(paths, name)?;
    std::fs::remove_file(&p).map_err(|e| coded("err_imatrix_io", &[&e.to_string()], format!("Could not read or write the importance matrix file: {e}")))?;
    if !plant(19) {
        let _ = std::fs::remove_file(meta_path(&p)); // planted (19): the record stays behind
    }
    Ok(())
}

/// `<model stem>.imatrix.gguf`, then `<model stem>-2.imatrix.gguf`, ...: a name that does not exist yet in `dir` (neither as a file nor as
/// a leftover `.part`). The stem is cleaned to plain characters, so the result always passes [`valid_name`].
pub fn output_name(dir: &std::path::Path, model_stem: &str) -> String {
    let mut clean: String = model_stem.chars().map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ' | '(' | ')') { c } else { '_' }).collect();
    while clean.contains("..") {
        clean = clean.replace("..", ".");
    }
    let clean: String = clean.trim_matches(|c: char| c == '.' || c == ' ').chars().take(120).collect();
    let clean = if clean.is_empty() { "model".to_string() } else { clean };
    for n in 1u32.. {
        let name = if n == 1 { format!("{clean}{SUFFIX}") } else { format!("{clean}-{n}{SUFFIX}") };
        if valid_name(&name) && !dir.join(&name).exists() && !dir.join(format!("{name}.part")).exists() {
            return name;
        }
    }
    unreachable!()
}
