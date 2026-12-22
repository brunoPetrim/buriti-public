//! SUP-02 of the security review of 2026-12-22: the llama.cpp package is code that Buriti starts, and it sits in the data folder next to the
//! program. Another program that can write there (or a bad disk) could swap `llama-server` or a library beside it. So:
//!
//! * when a package is extracted, [`record`] writes a manifest (SHA-256 and size of the executable and of every dynamic library of the package)
//!   in the DATA folder, beside the package folder and not inside it (`engine.manifest.json` for `engine/`, `engine-cuda.manifest.json` for
//!   `engine-cuda/`): the folder the engine process lives in is not where its own integrity record lives;
//! * before every start, [`verify_for_launch`] compares the package with the manifest and refuses (`err_engine_tampered`) when a file differs,
//!   is missing, or when a library appeared that the manifest does not know (a planted DLL is loaded by the executable);
//! * a package installed by an older version has no manifest: it is trusted as it is ONCE, a manifest is recorded and that is logged;
//! * a file is hashed again only when its (size, modified time) changed since the last time it was verified in this process, so a start costs
//!   milliseconds after the first one; a file larger than [`MAX_HASH_BYTES`] (the biggest CUDA libraries; at about 400 MB/s a file of this size
//!   costs about a second and a few of them a few seconds) is checked by presence and size only;
//! * `BURITI_ENGINE` (the owner's own path, set by environment) is not checked.
//!
//! What this does NOT do: it does not defend against a program that can also rewrite the manifest (same folder rights), and a file replaced
//! by one with the same size AND the same modified time after it was verified in this process is not seen until the next start of Buriti.

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::child_auth::a39_plant;

/// Files larger than this are checked by presence and size only.
pub const MAX_HASH_BYTES: u64 = 512 * 1024 * 1024;
/// How deep the package folder is searched (the executable sits at most 3 levels down; libraries beside it).
const DEPTH: u8 = 5;

#[derive(Serialize, Deserialize, Debug, Default, PartialEq)]
pub struct Manifest {
    pub version: u32,
    /// path relative to the package folder, with `/` -> what was installed
    pub files: BTreeMap<String, Entry>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Entry {
    pub size: u64,
    /// hex SHA-256; empty for a file larger than [`MAX_HASH_BYTES`] (size only)
    pub sha256: String,
}

/// Is this file something the package starts or loads? (`llama-server`, dynamic libraries.)
pub fn is_loadable(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n == "llama-server" || n == "llama-server.exe" || n.ends_with(".dll") || n.ends_with(".dylib") || n.ends_with(".so") || n.contains(".so.")
}

/// Is a file of this size hashed?
pub fn needs_hash(size: u64) -> bool {
    size <= MAX_HASH_BYTES
}

fn walk(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, depth - 1, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn rel_key(root: &Path, p: &Path) -> Option<String> {
    let r = p.strip_prefix(root).ok()?;
    let parts: Vec<String> = r.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    Some(parts.join("/"))
}

/// The package folder of an engine binary: the folder named `engine` or `engine-cuda` above it (the two folders of `Paths`). `None` for any
/// other place (a binary somewhere else is not a package of this program).
pub fn package_root(bin: &Path) -> Option<PathBuf> {
    bin.ancestors().skip(1).take(6).find(|a| matches!(a.file_name().and_then(|n| n.to_str()), Some("engine") | Some("engine-cuda"))).map(Path::to_path_buf)
}

/// Where the manifest of a package folder lives: beside it, in the data folder.
pub fn manifest_path_for(root: &Path) -> Option<PathBuf> {
    let name = root.file_name()?.to_str()?;
    Some(root.with_file_name(format!("{name}.manifest.json")))
}

fn hash_file(p: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// What the package folder holds now.
pub fn build(root: &Path) -> Result<Manifest, String> {
    let mut all = Vec::new();
    walk(root, DEPTH, &mut all);
    let mut files = BTreeMap::new();
    for p in all {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if !is_loadable(&name) {
            continue;
        }
        let Some(key) = rel_key(root, &p) else { continue };
        let size = std::fs::metadata(&p).map_err(|e| format!("{key}: {e}"))?.len();
        let sha256 = if needs_hash(size) { hash_file(&p).map_err(|e| format!("{key}: {e}"))? } else { String::new() };
        files.insert(key, Entry { size, sha256 });
    }
    Ok(Manifest { version: 1, files })
}

/// Writes the manifest of a package folder that was just extracted (or is trusted as it is).
pub fn record(root: &Path) -> Result<(), String> {
    let Some(path) = manifest_path_for(root) else { return Err("the engine folder has no name".into()) };
    let m = build(root)?;
    let bytes = serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?;
    crate::fsafe::write_atomic_private(&path, &bytes).map_err(|e| format!("could not write the engine manifest: {e}"))
}

/// (size, modified time) of the files whose hash matched in this process.
static VERIFIED: Mutex<Option<HashMap<PathBuf, (u64, SystemTime)>>> = Mutex::new(None);

fn cache_hit(p: &Path, size: u64, mtime: Option<SystemTime>) -> bool {
    if a39_plant(12) {
        return false; // planted: the cache is never used (every start hashes everything again)
    }
    let Some(t) = mtime else { return false };
    VERIFIED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(p)).is_some_and(|v| *v == (size, t))
}

fn cache_put(p: &Path, size: u64, mtime: Option<SystemTime>) {
    if let Some(t) = mtime {
        VERIFIED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(p.to_path_buf(), (size, t));
    }
}

/// Compares the package folder with a manifest. `Err(path of the first file that differs, is missing or is new)`. `hashed` counts the files
/// that had to be hashed (a test reads it to see the cache work).
pub fn check_counted(root: &Path, m: &Manifest, hashed: &mut usize) -> Result<(), String> {
    for (rel, e) in &m.files {
        let p = root.join(rel);
        let meta = std::fs::metadata(&p).map_err(|_| rel.clone())?;
        if !meta.is_file() || meta.len() != e.size {
            return Err(rel.clone());
        }
        if e.sha256.is_empty() {
            continue; // too large to hash: presence and size only
        }
        let mtime = meta.modified().ok();
        if cache_hit(&p, e.size, mtime) {
            continue;
        }
        *hashed += 1;
        let got = hash_file(&p).map_err(|_| rel.clone())?;
        if got != e.sha256 && !a39_plant(7) {
            return Err(rel.clone()); // planted 7: a changed file with the same size passes
        }
        cache_put(&p, e.size, mtime);
    }
    if !a39_plant(8) {
        // a library that the manifest does not know is loaded by the executable all the same
        let mut all = Vec::new();
        walk(root, DEPTH, &mut all);
        for p in all {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if !is_loadable(&name) {
                continue;
            }
            if let Some(k) = rel_key(root, &p) {
                if !m.files.contains_key(&k) {
                    return Err(k);
                }
            }
        }
    }
    Ok(())
}

pub fn check(root: &Path, m: &Manifest) -> Result<(), String> {
    check_counted(root, m, &mut 0)
}

fn tampered(file: &str) -> String {
    crate::errcode::coded(
        "err_engine_tampered",
        &[file],
        format!("The llama.cpp engine file '{file}' is not the one that was installed (changed, missing or added), so Buriti will not start it. Install the engine package again in Settings."),
    )
}

/// The verification of one package folder (see the module text). Like [`verify_for_launch`] without the choice of folder.
pub fn verify_package(root: &Path) -> Result<(), String> {
    verify_package_counted(root, &mut 0)
}

pub fn verify_package_counted(root: &Path, hashed: &mut usize) -> Result<(), String> {
    let Some(path) = manifest_path_for(root) else { return Ok(()) };
    match std::fs::read(&path) {
        Ok(bytes) => {
            let m: Manifest = serde_json::from_slice(&bytes).map_err(|_| tampered(&path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))?;
            check_counted(root, &m, hashed).map_err(|f| tampered(&f))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // a package installed by an older version: trusted as it is, once
            let name = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            eprintln!("[engine] no integrity manifest for the installed package '{name}': recording one from the files as they are now (the package is trusted this once)");
            if !a39_plant(13) {
                record(root)?;
            }
            Ok(())
        }
        Err(e) => Err(format!("could not read the engine manifest: {e}")),
    }
}

/// Called before llama-server (or its embedding/reranking twin) is started from `bin`. `Ok` for a binary that is not in a package folder of
/// this program, and for `BURITI_ENGINE`.
pub fn verify_for_launch(bin: &Path) -> Result<(), String> {
    if a39_plant(6) {
        return Ok(()); // planted: the check is skipped
    }
    if std::env::var_os("BURITI_ENGINE").is_some() {
        return Ok(());
    }
    match package_root(bin) {
        Some(root) => verify_package(&root),
        None => Ok(()),
    }
}

#[cfg(test)]
#[path = "integrity_tests.rs"]
mod integrity_tests;
