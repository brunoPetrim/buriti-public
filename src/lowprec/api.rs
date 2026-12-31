//! `GET /api/lowprec/model[?fresh=1]`: the "Low precision" panel of the Chat screen (`web/lowprec.js`). Owner only: the row
//! `/api/lowprec` of `lan::ROUTE_CLASSES` (it reads a model file of this computer for seconds).
//!
//! The answer is `measure::to_json` for the GGUF file chosen in Settings, or `{"available": false, "reason": ...}` with the reason
//! `no_model`, `not_gguf` (a model folder), `busy` (a scan is running), `cancelled` or `failed`. The scan runs on a blocking thread,
//! one at a time, ends by itself after `Limits::time`, and is cancelled when the request goes away (the page was closed). The last
//! answer is kept while the file does not change (same path, size and date), so opening the panel again costs nothing; `fresh=1`
//! measures again.
//!
//! `POST /api/lowprec/activations` (round a74): what rounding the ACTIVATIONS to FP8 changes in the logits of one short sentence
//! (`act.rs`). The model is run, in a child process with a time limit; the answer is `act::to_json` or `{"available": false,
//! "reason": ...}` with `no_model`, `not_gguf`, `busy` (a scan or a measurement is running), `busy_other` (a chat answer or another
//! heavy job uses the computer), `memory`, `arch` (a model whose forward pass does not go through the hook), `nothing`, `timeout`,
//! `cancelled` or `failed`. Nothing is kept: every press of the button measures. Only on a press of a button, never by itself.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use axum::{extract::{Query, State}, routing::{get, post}, Json, Router};
use serde::Deserialize;
use serde_json::Value;

use super::measure::{self, Limits};
use crate::native::gguf::Gguf;
use crate::server::Shared;

pub fn routes() -> Router<Shared> {
    Router::new().route("/lowprec/model", get(model)).route("/lowprec/activations", post(activations))
}

/// What identifies a file for the kept answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    pub path: PathBuf,
    pub len: u64,
    pub modified: Option<SystemTime>,
}

pub fn key_of(path: &Path) -> Option<Key> {
    let md = std::fs::metadata(path).ok()?;
    Some(Key { path: path.to_path_buf(), len: md.len(), modified: md.modified().ok() })
}

static LAST: Mutex<Option<(Key, Value)>> = Mutex::new(None);
static BUSY: AtomicBool = AtomicBool::new(false);

/// One scan at a time; the flag is released when the scan ends, however it ends.
struct BusyGuard;

impl BusyGuard {
    fn take() -> Option<BusyGuard> {
        BUSY.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).ok().map(|_| BusyGuard)
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::SeqCst);
    }
}

/// Sets the flag when the request future is dropped (the client went away), so the blocking scan stops at its next tensor.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Opens the file and scans it (blocking). Used by the route and by the tests.
pub fn scan(path: &Path, lim: &Limits, cancel: &AtomicBool) -> Value {
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(_) => return measure::unavailable("failed"),
    };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match measure::measure(&g, lim, cancel) {
        Some(r) => measure::to_json(&name, &r),
        None => measure::unavailable("cancelled"),
    }
}

#[derive(Default, Deserialize)]
struct Q {
    fresh: Option<u8>,
}

async fn model(State(st): State<Shared>, Query(q): Query<Q>) -> Json<Value> {
    let path = match st.settings.read().await.model_file(&st.paths) {
        Ok(p) => p,
        Err(_) => return Json(measure::unavailable("no_model")),
    };
    if !path.is_file() || !crate::config::is_gguf(&path) {
        return Json(measure::unavailable("not_gguf"));
    }
    let Some(key) = key_of(&path) else { return Json(measure::unavailable("failed")) };
    if q.fresh.unwrap_or(0) == 0 {
        if let Some((k, v)) = LAST.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if *k == key {
                return Json(v.clone());
            }
        }
    }
    let Some(busy) = BusyGuard::take() else { return Json(measure::unavailable("busy")) };
    let cancel = Arc::new(AtomicBool::new(false));
    let on_drop = CancelOnDrop(cancel.clone());
    let out = tokio::task::spawn_blocking(move || {
        let _busy = busy;
        scan(&path, &Limits::page(), &cancel)
    })
    .await
    .unwrap_or_else(|_| measure::unavailable("failed"));
    drop(on_drop); // the scan has ended: setting the flag now changes nothing
    if out["available"] == Value::Bool(true) && out["partial"] == Value::Bool(false) {
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, out.clone()));
    }
    Json(out)
}

/// Memory that must be free before the child is started, for a model file of `len` bytes: the file once more (the child maps it
/// again; what the system already holds of it is shared, so this is the careful figure) plus 1.5 GB for its buffers and the rest of
/// the computer.
pub fn act_memory_need(len: u64) -> u64 {
    len.saturating_add(1536 << 20)
}

/// `None` = unknown (the child is started; its own load fails cleanly if the memory is not there).
fn free_bytes() -> Option<u64> {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let b = crate::memavail::available_bytes(&sys);
    (b > 0).then_some(b)
}

async fn activations(State(st): State<Shared>) -> Json<Value> {
    let (path, threads) = {
        let s = st.settings.read().await;
        match s.model_file(&st.paths) {
            Ok(p) => (p, s.threads as usize),
            Err(_) => return Json(measure::unavailable("no_model")),
        }
    };
    if !path.is_file() || !crate::config::is_gguf(&path) {
        return Json(measure::unavailable("not_gguf"));
    }
    // the model is run: not while a chat answer, a training or another heavy job uses the computer
    if crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) {
        return Json(measure::unavailable("busy_other"));
    }
    let len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if free_bytes().is_some_and(|free| free < act_memory_need(len)) {
        return Json(measure::unavailable("memory"));
    }
    let Some(busy) = BusyGuard::take() else { return Json(measure::unavailable("busy")) };
    let cancel = Arc::new(AtomicBool::new(false));
    let on_drop = CancelOnDrop(cancel.clone());
    let out = tokio::task::spawn_blocking(move || {
        let _busy = busy;
        super::act::run_in_child(&super::act::ChildCmd::production(), &path, threads, &cancel)
    })
    .await
    .unwrap_or_else(|_| measure::unavailable("failed"));
    drop(on_drop); // the child has ended: setting the flag now changes nothing
    Json(out)
}
