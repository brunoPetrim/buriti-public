//! Automatic, visible fall back from the built-in engine to llama.cpp (D193).
//!
//! The saved choice (`Settings.engine_kind`) is never changed. When it is the built-in engine and the chosen model cannot run there,
//! the model is started in llama.cpp (if its package is installed) and the screen says so and why; if llama.cpp is not installed
//! nothing is downloaded: a clear message with the install button is shown instead. "Cannot run there" means:
//! - the catalog says so (`native: false`, an `experimental` entry is still tried), or
//! - the own engine refuses the model when it loads it (an architecture, quantization, tokenizer or chat format it does not know:
//!   the `err_arch`, `err_quant`, `err_tokenizer`, `err_pretok*`, `err_sp_arch`, `err_chat_template` and `err_split_native` errors).
//!   Any other failure (file missing, out of memory, a bug) is NOT a reason to switch engines and is shown as it is.
//!
//! `decide` is the pure rule (table-tested). `start` is the one place that starts an engine for the saved settings; `active_kind`
//! tells the rest of the program which engine is really serving, so every route keeps working on the engine in use.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use serde_json::{json, Value};

use crate::{
    config::{Paths, Settings},
    engine::Engine,
    errcode,
    server::Engines,
};

/// Load errors of the own engine that mean "this model is not supported here" (see the module comment).
pub const UNSUPPORTED_CODES: &[&str] = &["err_arch", "err_quant", "err_tokenizer", "err_pretok", "err_pretok_sc", "err_sp_arch", "err_chat_template", "err_split_native"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// the catalog entry of the model is not marked as running in the own engine
    Catalog,
    /// the own engine does not know this architecture (or chat format of it)
    Arch(String),
    /// another refusal of the own engine, with its English text
    Other(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// keep the saved engine (nothing to explain)
    Configured,
    /// start llama.cpp for this model
    Llama(Reason),
    /// llama.cpp would be needed but is not installed: say so, download nothing
    NeedInstall(Reason),
}

/// What the rule looks at. All plain values, so a test can try every case.
pub struct Facts<'a> {
    /// the SAVED engine (`native` or `llama`)
    pub engine_kind: &'a str,
    /// an MLX / Hugging Face model folder: only the own engine can run it, there is nothing to fall back to
    pub folder: bool,
    /// `catalog::native_state` of the catalog entry of this model (`verified`, `experimental`, `no`); `None` = not a catalog file
    pub catalog_state: Option<&'a str>,
    /// the llama.cpp package is on disk
    pub llama_installed: bool,
    /// what the own engine answered when it tried to load the model (a coded error or plain text), if it did
    pub native_error: Option<&'a str>,
}

/// Is this error one of the own engine saying "not supported"? `Some(reason)` if so.
pub fn unsupported_reason(err: &str) -> Option<Reason> {
    let (code, args, en) = errcode::parse(err)?;
    if !UNSUPPORTED_CODES.contains(&code.as_str()) {
        return None;
    }
    Some(match code.as_str() {
        "err_arch" | "err_sp_arch" | "err_chat_template" if !args.is_empty() => Reason::Arch(args[0].clone()),
        _ => Reason::Other(en),
    })
}

/// The rule. Pure: no files, no engines.
pub fn decide(f: &Facts) -> Decision {
    if f.engine_kind != "native" || f.folder {
        return Decision::Configured;
    }
    let reason = match (f.native_error, f.catalog_state) {
        (Some(e), _) => match unsupported_reason(e) {
            Some(r) => r,
            None => return Decision::Configured,
        },
        (None, Some("no")) => Reason::Catalog,
        _ => return Decision::Configured,
    };
    if f.llama_installed {
        Decision::Llama(reason)
    } else {
        Decision::NeedInstall(reason)
    }
}

/// The text the screen shows (a coded message: `err_fb_*` keys exist in every language). `need_install` picks the variant that asks for
/// the llama.cpp package.
pub fn message(need_install: bool, model: &str, reason: &Reason) -> String {
    let (m, tail_active, tail_install) = (
        model,
        "Your saved engine choice (built-in) is unchanged, and other models still use the built-in engine.",
        "Install llama.cpp with the button below (nothing is downloaded without your click); your saved engine choice (built-in) stays as it is.",
    );
    match (need_install, reason) {
        (false, Reason::Catalog) => errcode::coded("err_fb_using_catalog", &[m], format!("{m} does not run in the built-in engine yet, so llama.cpp runs it for now. {tail_active}")),
        (false, Reason::Arch(a)) => errcode::coded("err_fb_using_arch", &[m, a], format!("{m} uses the architecture \"{a}\", which the built-in engine does not support yet, so llama.cpp runs it for now. {tail_active}")),
        (false, Reason::Other(d)) => errcode::coded("err_fb_using_other", &[m, d], format!("The built-in engine cannot run {m} ({d}), so llama.cpp runs it for now. {tail_active}")),
        (true, Reason::Catalog) => errcode::coded("err_fb_install_catalog", &[m], format!("{m} does not run in the built-in engine yet and llama.cpp is not installed. {tail_install}")),
        (true, Reason::Arch(a)) => errcode::coded("err_fb_install_arch", &[m, a], format!("{m} uses the architecture \"{a}\", which the built-in engine does not support yet, and llama.cpp is not installed. {tail_install}")),
        (true, Reason::Other(d)) => errcode::coded("err_fb_install_other", &[m, d], format!("The built-in engine cannot run {m} ({d}) and llama.cpp is not installed. {tail_install}")),
    }
}

// ------------------------------------------------------------------------------------------------ what is in force now

#[derive(Clone, Debug)]
struct Note {
    /// the model this belongs to (`model_path` or `model` of the settings): a different model has no fall back
    key: String,
    model: String,
    need_install: bool,
    message: String,
}

/// The state of one program instance, found by the identity of its own engine (the `Arc` of `Engines::native`): the program has one,
/// and a test that builds its own engines has its own, so tests do not disturb each other.
#[derive(Default)]
struct Slot {
    /// bumped by every start, stop and settings change: a watcher that sees another number gives up
    gen: u64,
    note: Option<Note>,
}

// The key is a Weak of the engine, not its address: while the Weak exists the allocation cannot be freed, so no other engine can be
// given the same address and inherit this note. A slot whose engine is gone is dropped, which frees the address for a new, empty slot.
// (The old key was the bare address: a test that built its engines where a finished test's engines had been inherited that test's
// fall back, "using_llama" for another model; macOS CI of 0.9.4.)
static SLOTS: Mutex<Vec<(std::sync::Weak<dyn crate::engine::Engine>, Slot)>> = Mutex::new(Vec::new());

/// Runs `f` on the slot of these engines (created on first use).
fn with_slot<R>(e: &Engines, f: impl FnOnce(&mut Slot) -> R) -> R {
    let mut all = SLOTS.lock().unwrap_or_else(|x| x.into_inner());
    if !plant_slots(1) {
        all.retain(|(w, _)| w.strong_count() > 0);
    }
    let me = Arc::as_ptr(&e.native);
    let at = match all.iter().position(|(w, _)| std::ptr::addr_eq(w.as_ptr(), me)) {
        Some(at) => at,
        None => {
            all.push((Arc::downgrade(&e.native), Slot::default()));
            all.len() - 1
        }
    };
    f(&mut all[at].1)
}

/// Test-only, `BURITI_PLANT_A56_FBSLOT=1`: keep the slots of dead engines (the leak before the fix). Never true outside tests.
fn plant_slots(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A56_FBSLOT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Test-only: uses the slot of these engines (which also sweeps the slots of engines that are gone).
#[cfg(test)]
pub(crate) fn touch_slot_for_tests(e: &Engines) {
    with_slot(e, |_| ());
}

/// Test-only: is a slot kept for this engine? The Weak keeps its address reserved, so no other engine can answer for it.
#[cfg(test)]
pub(crate) fn has_slot_for_tests(w: &std::sync::Weak<dyn crate::engine::Engine>) -> bool {
    SLOTS.lock().unwrap_or_else(|x| x.into_inner()).iter().any(|(k, _)| std::ptr::addr_eq(k.as_ptr(), w.as_ptr()))
}

fn gen_of(e: &Engines) -> u64 {
    with_slot(e, |s| s.gen)
}

fn model_key(s: &Settings) -> String {
    if s.model_path.is_empty() { s.model.clone() } else { s.model_path.clone() }
}

fn file_name_of(s: &Settings) -> String {
    let p = if s.model_path.is_empty() { s.model.as_str() } else { s.model_path.as_str() };
    p.rsplit(['/', '\\']).next().unwrap_or(p).to_string()
}

/// The catalog entry whose file this is, if any.
fn catalog_entry(s: &Settings) -> Option<&'static crate::catalog::CatalogEntry> {
    let name = file_name_of(s);
    if name.is_empty() {
        return None;
    }
    crate::catalog::CATALOG.iter().find(|e| e.file == name)
}

/// A name for the messages: the catalog name, else the file name.
fn model_label(s: &Settings) -> String {
    catalog_entry(s).map(|e| e.name.to_string()).unwrap_or_else(|| file_name_of(s))
}

/// Forgets the fall back (a new start, a stop, a settings change) and tells the watchers to stop.
pub fn clear(e: &Engines) {
    with_slot(e, |s| {
        s.gen += 1;
        s.note = None;
    });
}

/// Which engine really serves the saved settings: llama.cpp while a fall back is in force for this model, else the saved one.
pub fn active_kind(e: &Engines, saved: &str, s: &Settings) -> String {
    let using_llama = saved == "native" && with_slot(e, |sl| sl.note.as_ref().is_some_and(|n| !n.need_install && n.key == model_key(s)));
    if using_llama { "llama".to_string() } else { saved.to_string() }
}

/// What `/api/engine/status` answers: the status of the engine in use, plus `fallback: {kind: "using_llama" | "need_install", model,
/// message}` while a fall back is in force or wanted. When llama.cpp is needed but missing nothing runs, so the state is `error` with the
/// explanation (the screen shows the install button from the `fallback` field).
pub fn merge_status(e: &Engines, s: &Settings, status: crate::engine::EngineStatus) -> Value {
    let note = with_slot(e, |sl| sl.note.clone()).filter(|n| n.key == model_key(s));
    let Some(n) = note else {
        // a25: the model runs without its vision/audio projector after the one retry (the page shows and announces it like a fall back note)
        let mut v = json!(status);
        if let (Some(m), true) = (crate::engine::mmproj_retry::note(), status.state != "error") {
            v["fallback"] = json!({ "kind": "no_mmproj", "model": "", "message": m });
        }
        return v;
    };
    let fb = json!({ "kind": if n.need_install { "need_install" } else { "using_llama" }, "model": n.model, "message": n.message });
    let mut v = if n.need_install { json!({ "state": "error", "message": n.message }) } else { json!(status) };
    v["fallback"] = fb;
    // item 107: llama.cpp standing in may itself have started without the projector; the page adds it to the line above the input
    if let (Some(m), false, false) = (crate::engine::mmproj_retry::note(), n.need_install, crate::engine::mmproj_retry::plant26(6)) {
        v["fallback"]["also"] = json!(m);
    }
    v
}

fn facts<'a>(paths: &Paths, s: &'a Settings, native_error: Option<&'a str>, state_buf: &'a mut String) -> Facts<'a> {
    *state_buf = catalog_entry(s).map(|e| crate::catalog::native_state(e).to_string()).unwrap_or_default();
    Facts {
        engine_kind: &s.engine_kind,
        folder: crate::hfmodel::folder::selects_folder(s),
        catalog_state: if state_buf.is_empty() { None } else { Some(state_buf.as_str()) },
        llama_installed: paths.engine_binary().is_file(),
        native_error,
    }
}

async fn stop_if_running(e: &Arc<dyn Engine>) {
    if e.status().await.state != "stopped" {
        e.stop().await;
    }
}

/// Starts the engine for these settings. Without a fall back this is exactly `engine.start(s)` of the saved engine; with the built-in
/// engine it also watches the load: if the own engine refuses the model as unsupported, llama.cpp takes over (or the install message is
/// shown) and the note says why. Returns `Err` for what the caller must show (a plain failure, or llama.cpp missing).
pub async fn start(engines: &Engines, paths: &Paths, s: &Settings) -> Result<(), String> {
    clear(engines);
    let gen = gen_of(engines);
    if s.engine_kind != "native" {
        stop_if_running(&engines.native).await;
        return engines.llama.start(s).await;
    }
    stop_if_running(&engines.llama).await;
    let mut buf = String::new();
    let first = decide(&facts(paths, s, None, &mut buf));
    if first != Decision::Configured {
        return take_over(engines, s, first, gen).await;
    }
    if let Err(e) = engines.native.start(s).await {
        let mut buf = String::new();
        return match decide(&facts(paths, s, Some(e.as_str()), &mut buf)) {
            Decision::Configured => Err(e),
            d => take_over(engines, s, d, gen).await,
        };
    }
    // the load runs in the background: look at its end. Cheap (one status read every 200 ms) and it ends with the load.
    let (engines2, paths2, s2) = (Engines { llama: engines.llama.clone(), native: engines.native.clone() }, paths.clone(), s.clone());
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(200)).await;
            if gen_of(&engines2) != gen {
                return;
            }
            let st = engines2.native.status().await;
            match st.state {
                "starting" => continue,
                "error" => {
                    let msg = st.message.unwrap_or_default();
                    let mut buf = String::new();
                    let d = decide(&facts(&paths2, &s2, Some(msg.as_str()), &mut buf));
                    if d != Decision::Configured {
                        if let Err(e) = take_over(&engines2, &s2, d, gen).await {
                            eprintln!("[fallback] {}", errcode::english(&e));
                        }
                    }
                    return;
                }
                _ => return,
            }
        }
    });
    Ok(())
}

/// Puts the fall back in force: stops the own engine, records the note, starts llama.cpp (or reports that it is missing).
async fn take_over(engines: &Engines, s: &Settings, d: Decision, gen: u64) -> Result<(), String> {
    let (need_install, reason) = match d {
        Decision::Llama(r) => (false, r),
        Decision::NeedInstall(r) => (true, r),
        Decision::Configured => return Ok(()),
    };
    engines.native.stop().await;
    let model = model_label(s);
    let msg = message(need_install, &model, &reason);
    let note = Note { key: model_key(s), model, need_install, message: msg.clone() };
    // the user may have stopped or changed the model meanwhile
    if !with_slot(engines, |sl| (sl.gen == gen).then(|| sl.note = Some(note)).is_some()) {
        return Ok(());
    }
    eprintln!("[fallback] {}", errcode::english(&msg));
    if need_install {
        return Err(msg);
    }
    engines.llama.start(s).await
}

/// The saved settings with `engine_kind` replaced by the engine that really serves (llama.cpp while a fall back is in force for this
/// model). The memory plans, the slots plan and the LoRA checks describe THIS engine, not the saved one (m25, D203 follow-up); the
/// saved settings themselves are never written from this copy.
pub fn effective(e: &Engines, s: &Settings) -> Settings {
    let mut x = s.clone();
    x.engine_kind = active_kind(e, &s.engine_kind, s);
    x
}

/// The engine that WILL serve `s` when it is started, as far as that is known before loading: llama.cpp when the catalog says the
/// built-in engine does not run this model (the fall back `start` would take at once), else the saved one. A model the built-in
/// engine only refuses while loading it is not known here (it is judged on the saved engine until the load says otherwise). Pure of
/// engines: the swap by name (`v1_swap`) judges the memory of the NEW model with this, not with the engine of the model it replaces.
pub fn planned_kind(paths: &Paths, s: &Settings) -> String {
    let mut buf = String::new();
    if decide(&facts(paths, s, None, &mut buf)) == Decision::Configured {
        s.engine_kind.clone()
    } else {
        "llama".to_string()
    }
}

/// Waits until the engine that serves `s` after `start` is ready, following a fall back: a refusal of the built-in engine is not an
/// error while the fall back takes over (the watcher of `start` acts within about 200 ms), and `need_install` is the answer when
/// llama.cpp is missing. `Err` carries the text to show. Used by the `/v1` model switch.
pub async fn wait_ready(engines: &Engines, paths: &Paths, s: &Settings, limit: Duration) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut waiting_for_takeover: Option<std::time::Instant> = None;
    loop {
        if let Some(n) = with_slot(engines, |sl| sl.note.clone()).filter(|n| n.need_install && n.key == model_key(s)) {
            return Err(n.message);
        }
        let kind = active_kind(engines, &s.engine_kind, s);
        let st = engines.get(&kind).status().await;
        match st.state {
            "starting" if t0.elapsed() < limit => tokio::time::sleep(Duration::from_millis(50)).await,
            "ready" | "sleeping" => return Ok(()),
            "starting" => return Err("the model took too long to load".into()),
            _ => {
                let msg = st.message.unwrap_or_else(|| format!("engine state: {}", st.state));
                // the built-in engine refused the model and llama.cpp is about to start, or llama.cpp was chosen a moment ago and has not
                // reported "starting" yet: give the watcher a few seconds before calling it a failure
                let mut buf = String::new();
                let refused = kind == "native" && s.engine_kind == "native" && decide(&facts(paths, s, Some(msg.as_str()), &mut buf)) != Decision::Configured;
                if refused || kind != s.engine_kind {
                    let since = *waiting_for_takeover.get_or_insert_with(std::time::Instant::now);
                    if since.elapsed() < Duration::from_secs(5) {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                }
                return Err(msg);
            }
        }
    }
}

#[cfg(test)]
mod tests;
