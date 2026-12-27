//! Which embedding model the document search uses (D142): the choices of the catalog, a recommendation for the machine
//! and the default when the user does not choose. Pure functions; `mod.rs` adds what needs the app state.

use std::path::Path;

use crate::catalog::{CatalogEntry, CATALOG};

pub const QWEN3: &str = "qwen3-embedding-0.6b";
pub const GEMMA: &str = "embeddinggemma-300m";
pub const BGE: &str = "bge-m3";

/// RAM (MB) below which the smallest model is recommended: a 334 MB file and a 2K context leave room for the chat model.
pub const SMALL_RAM_MB: u64 = 6 * 1024;
/// The recommendation for a roomy machine (to be set from the measurement of D142).
pub const LARGE_RAM_PICK: &str = QWEN3;

/// The catalog id recommended for a computer with `ram_total_mb`. `llama_ready` = the package llama-server is installed:
/// without it only the models of the own engine can run, so that one is recommended (never a choice that cannot work).
pub fn recommend(ram_total_mb: u64, llama_ready: bool) -> &'static str {
    if !llama_ready {
        QWEN3
    } else if ram_total_mb < SMALL_RAM_MB {
        GEMMA
    } else {
        LARGE_RAM_PICK
    }
}

pub fn entries() -> impl Iterator<Item = &'static CatalogEntry> {
    CATALOG.iter().filter(|e| e.embedding && !e.rerank && !e.decision && !e.translation)
}

/// The file used when the user does not choose: `BURITI_EMBED_MODEL` if it is there, else the recommended model if installed,
/// else the first installed one that can run (own engine, or llama.cpp when it is installed).
pub fn default_file(models: &Path, ram_total_mb: u64, llama_ready: bool) -> Option<String> {
    let env = std::env::var("BURITI_EMBED_MODEL").ok().map(|s| s.trim().to_string()).filter(|s| crate::config::valid_model_name(s));
    if let Some(e) = env.filter(|n| models.join(n).is_file()) {
        return Some(e);
    }
    let rec = recommend(ram_total_mb, llama_ready);
    let can_run = |e: &&CatalogEntry| (crate::catalog::own_engine_tries(e) || llama_ready) && models.join(e.file).is_file();
    entries().filter(can_run).min_by_key(|e| e.id != rec).map(|e| e.file.to_string())
}
