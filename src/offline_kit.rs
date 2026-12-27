//! D147: the list of files for an "offline kit": what IT can download on a permitted machine, verify and hand over.
//!
//! `GET /api/offline-kit` (session token, like the other routes) returns it from the data compiled into THIS build, so it
//! matches the installed version exactly: every GGUF model (and the companion `mmproj` and the shards of a split model),
//! the Whisper models and the MLX model folders, each with its size, its SHA-256 and its URL; the Hugging Face and GitHub
//! hosts; and how the packages (llama.cpp, Whisper, CUDA) are found. `tools/offline-kit.js` prints it as a table. Nothing
//! here reads the user's data, the settings or a key, and nothing touches the network.

use axum::Json;
use serde_json::{json, Value};

use crate::{catalog, catalog_mlx, download, netfail, whisper};

fn file_row(kind: &str, id: &str, name: &str, file: &str, folder: &str, size: u64, sha256: &str, url: &str, license: &str) -> Value {
    json!({ "kind": kind, "id": id, "name": name, "file": file, "folder": folder, "size": size, "sha256": sha256, "url": url, "license": license })
}

/// Every file, one row each. A split model gives one row per shard (its catalog row only points at the first one).
pub fn files() -> Vec<Value> {
    let mut v = Vec::new();
    for e in catalog::CATALOG {
        match catalog::parts_for(e.id) {
            Some(parts) => {
                for p in parts {
                    v.push(file_row("model-part", e.id, e.name, p.file, "models", p.size, p.sha256, p.url, e.license));
                }
            }
            None => v.push(file_row("model", e.id, e.name, e.file, "models", e.size, e.sha256, e.url, e.license)),
        }
        if let Some(m) = catalog::mmproj_for(e.id) {
            v.push(file_row("mmproj", e.id, e.name, &catalog::mmproj_file(e), "models", m.size, m.sha256, m.url, e.license));
        }
    }
    for m in whisper::models::MODELS {
        v.push(file_row("whisper-model", m.id, m.file, m.file, "whisper-models", m.size, m.sha256, m.url, "MIT"));
    }
    let m = &crate::vad::MODEL;
    v.push(file_row("whisper-vad", m.id, m.file, m.file, "whisper-models", m.size, m.sha256, m.url, "MIT"));
    for e in catalog_mlx::MLX_CATALOG {
        for f in e.files {
            v.push(file_row("mlx-file", e.id, e.name, f.name, &format!("models/mlx/{}", e.id), f.size, f.sha256, f.url, e.license));
        }
    }
    v
}

/// The packages the app downloads from GitHub: not in `files` because their hash is read from GitHub at download time.
fn packages() -> Value {
    json!([
        { "kind": "llama.cpp", "folder": "engine", "releases": download::RELEASES_URL,
          "asset_suffix": { "cpu": download::engine_asset_suffix("cpu").ok(), "vulkan": download::engine_asset_suffix("vulkan").ok() },
          "note": "the asset is named llama-<tag>-<suffix>; the app takes the SHA-256 from the digest of the GitHub release; extract the WHOLE archive into the folder (llama-server and its libraries side by side)" },
        { "kind": "whisper.cpp", "folder": "whisper-engine", "releases": "https://api.github.com/repos/ggml-org/whisper.cpp/releases",
          "asset": whisper::this_asset(),
          "note": "the newest bNNNN release that has the asset; the same digest rule" },
        { "kind": "llama.cpp-cuda", "folder": "engine-cuda", "releases": download::cuda::CUDA_RELEASES_URL,
          "note": "two archives (the program and the CUDA runtime); easier to install by the app, see tools/offline-kit.js" }
    ])
}

pub fn kit() -> Value {
    json!({
        "app": "buriti",
        "version": env!("CARGO_PKG_VERSION"),
        "data_folder": "buriti-data (next to the program), or the folder of BURITI_HOME",
        "hosts": netfail::hosts_json(),
        "files": files(),
        "packages": packages(),
        "system": { "os": std::env::consts::OS, "arch": std::env::consts::ARCH },
    })
}

pub async fn handler() -> Json<Value> {
    Json(kit())
}

#[cfg(test)]
#[path = "offline_kit_tests.rs"]
mod tests;
