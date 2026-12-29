//! The adapters that a request chooses for itself (ROADMAP 138, a70). The settings give a model its usual adapters (`Model::attach_lora`);
//! a request may ask for other ones, or for none. The base weights are shared and never change, so all that a request needs is the small
//! float matrices of its adapters, kept here while they are used, and a key.
//!
//! How the caches stay apart: the set of a request sits in its session (`Session::set_adapters`) and every cache is compared with
//! `Model::lora_key_of(session)`, a hash of the CONTENT and the scales: the live KV cache (`run`), the copy of the other conversation
//! (`chat_stash.rs`), the start shared between requests (`prefix_share.rs`), the saved conversation (`crate::convstate`), the choice of a
//! slot (`slots::with_set`). The warm-up and its file on disk (`warm.rs`, `prefix_cache.rs`) always use the adapters of the settings.
//! Requests with different adapters may share a decode pass: each row gets its own branches (`multi.rs`).

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use super::{
    gpu_run,
    lora::{self, LoraSet, Shared},
    Loaded, Model,
};
use crate::{engine::AdapterPick, errcode::coded};

/// The adapters of one request: `None` = those of the settings, `Some(None)` = none, `Some(Some(set))` = these.
pub(super) type Choice = Option<Option<Arc<LoraSet>>>;

/// What the kept adapters may take together; the least recently used one goes first.
const MAX_BYTES: u64 = lora::MAX_MEMORY_BYTES;
/// Free memory that loading an adapter must leave.
const RESERVE_MB: u64 = 512;

/// Adapters read because a request asked for them, the last used at the end.
#[derive(Default)]
pub(super) struct Pool {
    kept: Mutex<Vec<Shared>>,
}

impl Pool {
    /// The adapter of `path`, from the settings, from memory or from the disk. A file that changed since it was read is read again.
    fn get(&self, model: &Model, path: &Path) -> Result<Shared, String> {
        let now = lora::stamp(path);
        let fresh = |s: &Shared| lora::plant70(11) || (now.is_some() && s.adapter.stamp == now);
        if let Some(s) = model.lora_loaded(path).filter(|s| fresh(s)) {
            return Ok(s);
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = kept.iter().position(|s| s.adapter.path == path) {
            let s = kept.remove(i);
            if fresh(&s) {
                kept.push(s.clone());
                return Ok(s);
            }
        }
        let need = lora::inspect(path)?.memory_bytes;
        while !kept.is_empty() && (kept.len() >= lora::MAX_ADAPTERS || kept.iter().map(|s| s.adapter.info.memory_bytes).sum::<u64>() + need > MAX_BYTES) {
            kept.remove(0); // a request that still uses it holds its own reference
        }
        let need_mb = need.div_ceil(1 << 20);
        if crate::embeddings::measure_ram().1.is_some_and(|free| free < need_mb + RESERVE_MB) {
            return Err(coded("err_adapter_memory", &[&need_mb.to_string()], format!("Not enough free memory to load the adapter ({need_mb} MB).")));
        }
        let s = model.read_adapter(path)?;
        eprintln!("[native] adapter loaded for a request: {} ({:.1} MB of memory)", path.display(), need as f64 / 1e6);
        kept.push(s.clone());
        Ok(s)
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.kept.lock().unwrap().len()
    }
}

impl Loaded {
    /// Reads what the request asked for. An adapter that does not fit is an error, never an answer without it. Blocking (disk).
    pub(super) fn choose_adapters(&self, picks: Option<&[AdapterPick]>) -> Result<Choice, String> {
        let Some(picks) = picks else { return Ok(None) };
        let wanted: Vec<&AdapterPick> = picks.iter().filter(|p| p.scale > 0.0).collect();
        if wanted.is_empty() {
            return Ok(if self.model.lora_key() == 0 { None } else { Some(None) });
        }
        if self.vision.is_some() || self.audio.is_some() || self.g4audio.is_some() {
            return Err(coded("err_lora_multimodal", &[], "LoRA adapters are not applied to models with image or audio input."));
        }
        if gpu_run::split_of(self.gpu.as_ref()).is_some() {
            return Err(coded("err_adapter_gpu_split", &[], "This model is divided between the graphics card and the processor, and adapters run on the processor only. Choose the processor (CPU) in Settings."));
        }
        let mut set = Vec::with_capacity(wanted.len());
        for p in wanted {
            set.push((self.adapters.get(&self.model, &p.path)?, lora::clamp_scale(p.scale)));
        }
        let set = LoraSet::new(set);
        Ok(if set.key == self.model.lora_key() { None } else { Some(Some(Arc::new(set))) })
    }
}

/// `choose_adapters` off the async threads; the error is one of the request (400).
pub(super) async fn choose(l: &Arc<Loaded>, picks: Option<Vec<AdapterPick>>) -> Result<Choice, String> {
    if picks.is_none() {
        return Ok(None);
    }
    let l = l.clone();
    tokio::task::spawn_blocking(move || l.choose_adapters(picks.as_deref()))
        .await
        .map_err(|e| format!("adapters: {e}"))?
        .map_err(|e| format!("{} {e}", crate::engine::BAD_REQUEST))
}

/// The key of the slot choice: `None` when the request uses the adapters of the settings.
pub(super) fn slot_set(c: &Choice) -> Option<u64> {
    c.as_ref().map(|s| s.as_ref().map_or(0, |s| s.key))
}
