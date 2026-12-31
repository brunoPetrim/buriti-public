//! D129: the Translate dialog has its OWN model, separate from the chat's.
//!
//! `POST /api/translate` runs one translation in a second instance of the own engine (CPU), whatever engine answers the chat
//! (llama.cpp or own), the way the dedicated embedding model does (D77): loaded on demand, kept while it is used (the same
//! `idle_unload` setting unloads it, through `IdleEngine`), or loaded and dropped per request when memory is tight. The memory
//! plan is `embeddings::plan` (the same measured-RAM rule): resident when roomy, on demand when tight, a coded refusal with the
//! numbers when the second model does not fit next to the chat model. One translation at a time; closing the response cancels it;
//! nothing is written to the history. A catalog entry with `translation: true` is accepted whatever its `native` flag says
//! (the own engine does not look at it; the flag only tells the page which engine the CHAT may use).
//!
//! a71: the Opus-MT models (`translate_opus`) are encoder-decoders too, but each one has its own pairs of languages; they are not in the
//! catalog of chat models: the window itself downloads them.
//!
//! `GET /api/translate/models` lists the translation models (catalog entries with the flag, plus installed files named
//! `translategemma*` or `madlad400*`), whether each is installed, its size and its published per-language accuracy table
//! (`translate_tiers`).
//!
//! a64: two kinds of model. The chat kind (TranslateGemma) gets a long written instruction; the `seq2seq` kind (MADLAD-400, an
//! encoder-decoder, `src/native/seq2seq/`) gets the plain text and the target language, translates sentence by sentence and reports its
//! progress (`buriti_progress`). Hy-MT3 (a70) is a chat model with the short instruction of its card (`translate_hymt`). TranslatePsy-AfriSLM (a74) is a chat
//! model too, asked with the system and the user message of its card, only between English and its 19 African languages (`translate_afrislm`). `seq2seq::engine::TranslationEngine` picks the engine from the header of the file.

use std::{
    collections::HashMap,
    convert::Infallible,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::{
    config::Settings,
    embeddings::{measure_ram, plan, Mode, PlanInput},
    engine::{ChatMsg, ChatRequest, Engine},
    errcode::coded,
    native::model::seq2seq,
    server::{active, Shared},
    translate_afrislm, translate_hymt, translate_opus,
    translate_typed::{instruction, lang_name},
};

pub const MAX_CHARS: usize = 20_000;
/// Longest wait for the translation model to load.
const LOAD_TIMEOUT: Duration = Duration::from_secs(900);

type ApiErr = (StatusCode, String);

pub struct Translator {
    engine: Arc<dyn Engine>,
    busy: Arc<AtomicBool>,
    /// the file the engine was started with
    loaded: tokio::sync::Mutex<Option<PathBuf>>,
}

static REGISTRY: OnceLock<Mutex<HashMap<u16, Arc<Translator>>>> = OnceLock::new();

/// Tests: the engine that answers translations of the server on `port`.
#[cfg(test)]
pub fn install_for_test(port: u16, engine: Arc<dyn Engine>) {
    let t = Arc::new(Translator { engine, busy: Arc::new(AtomicBool::new(false)), loaded: tokio::sync::Mutex::new(None) });
    REGISTRY.get_or_init(Default::default).lock().unwrap().insert(port, t);
}

fn translator(st: &Shared) -> Arc<Translator> {
    let mut reg = REGISTRY.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    reg.entry(st.port)
        .or_insert_with(|| {
            let eng: Arc<dyn Engine> = Arc::new(crate::idle::IdleEngine::new(Arc::new(seq2seq::engine::TranslationEngine::new(st.paths.clone())), st.paths.clone()));
            Arc::new(Translator { engine: eng, busy: Arc::new(AtomicBool::new(false)), loaded: tokio::sync::Mutex::new(None) })
        })
        .clone()
}

// ------------------------------------------------------------------ the models

pub struct TrModel {
    /// catalog id, or the file name for a local file
    pub id: String,
    pub name: String,
    pub file: String,
    pub size: u64,
    pub installed: bool,
    pub desc: String,
    /// the key of its accuracy table (`translate_tiers`)
    pub key: String,
    /// an encoder-decoder translation model (sentence by sentence, plain text) instead of a chat model with an instruction
    pub seq2seq: bool,
    /// Hy-MT3 (`translate_hymt`): a chat model with its own short instruction and its own list of languages
    pub hymt: bool,
    /// TranslatePsy-AfriSLM (`translate_afrislm`): a chat model with a system message, English on one side of every pair
    pub afri: bool,
    /// an Opus-MT model (`translate_opus`), with its own languages on each side
    pub opus: Option<&'static translate_opus::OpusModel>,
}

/// The catalog entries that are encoder-decoder models.
pub fn is_seq2seq_id(id: &str) -> bool {
    id == "madlad400-3b-mt"
}

fn is_translategemma_file(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.ends_with(".gguf") && l.contains("translategemma") && !l.contains("mmproj")
}

/// Other sizes and quantizations of the same family (`madlad400-3b-mt-q8_0.gguf`...).
fn is_madlad_file(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.ends_with(".gguf") && l.contains("madlad400") && l.contains("-mt")
}

/// Catalog entries with `translation: true` plus installed local files named `translategemma*`, `madlad400*-mt*`, `hy-mt3*` or `translatepsy-afrislm*` that no entry covers.
pub fn list_models(models_dir: &std::path::Path) -> Vec<TrModel> {
    let mut out: Vec<TrModel> = crate::catalog::CATALOG
        .iter()
        .filter(|e| e.translation)
        .map(|e| TrModel {
            id: e.id.to_string(),
            name: e.name.to_string(),
            file: e.file.to_string(),
            size: e.size,
            installed: models_dir.join(e.file).is_file(),
            desc: e.desc.to_string(),
            key: e.id.to_string(),
            seq2seq: is_seq2seq_id(e.id),
            hymt: translate_hymt::is_id(e.id),
            afri: translate_afrislm::is_id(e.id),
            opus: None,
        })
        .collect();
    if let Ok(rd) = std::fs::read_dir(models_dir) {
        let mut extra: Vec<TrModel> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let (madlad, hymt, afri) = (is_madlad_file(&name), translate_hymt::is_file(&name), translate_afrislm::is_file(&name));
                ((is_translategemma_file(&name) || madlad || hymt || afri) && !out.iter().any(|m| m.file == name)).then(|| TrModel {
                    id: name.clone(),
                    name: name.clone(),
                    size: e.metadata().map(|m| m.len()).unwrap_or(0),
                    file: name,
                    installed: true,
                    desc: String::new(),
                    key: if afri { translate_afrislm::ID } else if hymt { translate_hymt::ID } else if madlad { "madlad400-3b-mt" } else { "translategemma-4b" }.to_string(),
                    seq2seq: madlad,
                    hymt,
                    afri,
                    opus: None,
                })
            })
            .collect();
        extra.sort_by(|a, b| a.file.cmp(&b.file));
        out.extend(extra);
    }
    out.extend(translate_opus::list(models_dir));
    out
}

/// A model of the request: a catalog id with the flag, or the file name of a listed model. Err = the coded reason.
pub fn resolve(models_dir: &std::path::Path, requested: &str) -> Result<(TrModel, PathBuf), String> {
    let all = list_models(models_dir);
    let Some(m) = all.into_iter().find(|m| m.id == requested || m.file == requested) else {
        return Err(coded("err_tr_model_not_allowed", &[requested], format!("{requested} is not a translation model.")));
    };
    let path = models_dir.join(&m.file);
    if m.opus.is_some() && (!m.installed || !crate::config::is_gguf(&path)) {
        return Err(coded("err_opus_not_installed", &[&m.name], format!("The translation model {} is not on this computer yet. Download it in the Translate window.", m.name)));
    }
    if !m.installed || !path.is_file() || !crate::config::is_gguf(&path) {
        return Err(coded("err_tr_not_installed", &[&m.name], format!("The translation model {} is not installed. Download it in the Models tab.", m.name)));
    }
    Ok((m, path))
}

/// `GET /api/translate/models`
pub async fn models_handler(State(st): State<Shared>) -> Json<Value> {
    let dir = st.paths.models.clone();
    let list = tokio::task::spawn_blocking(move || list_models(&dir)).await.unwrap_or_default();
    let items: Vec<Value> = list
        .iter()
        .map(|m| json!({ "id": m.id, "name": m.name, "file": m.file, "size": m.size, "installed": m.installed, "desc": m.desc,
            "tiers": crate::translate_tiers::table_json(&m.key), "tier_cutoff": if m.key == "translategemma-4b" { json!((f64::from(crate::translate_tiers::CUTOFF_4B) * 100.0).round() / 100.0) } else { Value::Null },
            // a64: what the page needs to know about the other kind (the languages it has; the ones probably learned without parallel text)
            "seq2seq": m.seq2seq, "plain": m.hymt,
            // a74: the codes of the one language every pair of this model must have on one side (English), or null
            "pivot": if m.afri { json!(translate_afrislm::ENGLISH) } else { Value::Null },
            "opus": m.opus.map(translate_opus::info),
            // the languages it reads, when they are not the ones it writes (`langs`)
            "src_langs": m.opus.map(|o| o.from),
            "langs": if let Some(o) = m.opus { json!(o.to.iter().map(|l| l.0).collect::<Vec<_>>()) } else if m.seq2seq { json!(seq2seq::langs::LANGS.iter().map(|l| l.0).collect::<Vec<_>>()) } else if m.hymt { json!(translate_hymt::LANGS.iter().map(|l| l.0).collect::<Vec<_>>()) } else if m.afri { json!(translate_afrislm::LANGS.iter().map(|l| l.0).collect::<Vec<_>>()) } else { Value::Null },
            "weak_langs": if m.seq2seq && m.opus.is_none() { json!(seq2seq::langs::NO_PARALLEL) } else { Value::Null } }))
        .collect();
    Json(json!({ "models": items, "max_chars": MAX_CHARS }))
}

// ---------------------------------------------------------------- the request

/// The text the model receives: its long instruction (the typed form of the template, D129) or, with an unknown source, the
/// variant without the source language.
pub fn build_prompt(source: &str, target: &str, text: &str) -> Result<String, String> {
    let bad = || coded("err_tr_bad_request", &[], "The translation request is invalid (a model, a target language and a text are required; the text has at most 20,000 characters).");
    if text.trim().is_empty() || text.chars().count() > MAX_CHARS {
        return Err(bad());
    }
    if source == "auto" {
        let (tc, tn) = lang_name(target).ok_or_else(|| coded("err_typed_lang", &[target], format!("Unknown language code '{target}' for this translation model.")))?;
        return Ok(format!(
            "You are a professional translator. Your goal is to accurately convey the meaning and nuances of the original text while adhering to {tn} ({tc}) grammar, vocabulary, and cultural sensitivities.\nProduce only the {tn} ({tc}) translation, without any additional explanations or commentary. Please translate the following text into {tn} ({tc}):\n\n\n{}",
            text.trim()
        ));
    }
    if lang_name(source).is_some_and(|s| lang_name(target).is_some_and(|t| s.0 == t.0)) {
        return Err(bad());
    }
    instruction(source, target, text)
}

/// The message an encoder-decoder model receives: the text as it is, the target language in the role. The source language is not told to
/// the model (it has no place for it); it is only checked. `beams`: 1 = greedy.
pub fn seq2seq_message(source: &str, target: &str, text: &str, beams: usize) -> Result<ChatMsg, String> {
    if text.trim().is_empty() || text.chars().count() > MAX_CHARS || seq2seq::langs::same(source, target) {
        return Err(coded("err_tr_bad_request", &[], "The translation request is invalid (a model, a target language and a text are required; the text has at most 20,000 characters)."));
    }
    let missing = |code: &str| seq2seq::langs::tag_of(code).is_none();
    if let Some(code) = [target, source].into_iter().find(|c| missing(c) && !(*c == "auto" && !missing(target))) {
        return Err(coded("err_tr_lang_model", &[code], format!("This translation model does not have the language '{code}'.")));
    }
    Ok(ChatMsg { role: seq2seq::engine::role(target, beams), content: text.trim().to_string() })
}

/// The memory rule (the one of the dedicated embedding model): resident when roomy, loaded per request when tight, a coded refusal
/// with the numbers when the second model does not fit next to the chat model.
pub fn memory_mode(i: &PlanInput, name: &str, size: u64) -> Result<Mode, String> {
    let p = plan(&PlanInput { embed_bytes: Some(size), ..*i });
    if p.mode != Mode::Shared {
        return Ok(p.mode);
    }
    let gb = |mb: f64| format!("{:.1}", mb / 1024.0);
    let (need, free) = (gb(size as f64 / 1_048_576.0), gb(p.free_mb.max(0) as f64));
    Err(coded("err_tr_no_ram", &[name, &need, &free], format!("{name} needs about {need} GB, but only about {free} GB of memory are free next to the chat model. Close other programs or stop the chat model, then try again.")))
}

/// Settings of the translation engine: the chat's, with the model replaced and everything that belongs to the chat removed.
fn engine_settings(chat: &Settings, path: &std::path::Path) -> Settings {
    Settings {
        model: String::new(),
        model_path: path.to_string_lossy().to_string(),
        engine_kind: "native".into(),
        processor: "cpu".into(),
        gpu_layers: 0,
        lora: vec![],
        fim_model: String::new(),
        fim_model_path: String::new(),
        draft_model: String::new(),
        fim_mode: "off".into(),
        parallel: "1".into(),
        ..chat.clone()
    }
}

/// Lets the file `path` go before it is deleted; a running translation keeps it (409).
pub async fn release(st: &Shared, path: &std::path::Path) -> Result<(), ApiErr> {
    let tr = translator(st);
    if tr.busy.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return Err((StatusCode::CONFLICT, coded("err_tr_busy", &[], "A translation is already running. Wait for it to finish or cancel it.")));
    }
    let _guard = BusyGuard(tr.busy.clone());
    let mut loaded = tr.loaded.lock().await;
    if loaded.as_deref() == Some(path) {
        tr.engine.stop().await;
        *loaded = None;
    }
    Ok(())
}

struct BusyGuard(Arc<AtomicBool>);

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn event(v: Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

fn error_event(e: &str) -> Bytes {
    let v = serde_json::from_str::<Value>(e).ok().filter(|v| v.get("code").is_some()).unwrap_or_else(|| json!({ "en": e }));
    event(json!({ "buriti_error": v }))
}

/// `POST /api/translate` with `{ model, source, target, text, max_tokens? }`.
pub async fn handler(State(st): State<Shared>, Json(body): Json<Value>) -> Result<Response, ApiErr> {
    let bad = |e: String| (StatusCode::BAD_REQUEST, e);
    let field = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let (model, source, target, text) = (field("model"), field("source"), field("target"), field("text"));
    if model.is_empty() || target.is_empty() || source.is_empty() {
        return Err(bad(coded("err_tr_bad_request", &[], "The translation request is invalid (a model, a target language and a text are required; the text has at most 20,000 characters).")));
    }
    let dir = st.paths.models.clone();
    let m2 = model.clone();
    let (tm, path) = tokio::task::spawn_blocking(move || resolve(&dir, &m2)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?.map_err(|e| {
        let code = crate::errcode::parse(&e).map(|(c, _, _)| c).unwrap_or_default();
        (if ["err_tr_not_installed", "err_opus_not_installed"].contains(&code.as_str()) { StatusCode::NOT_FOUND } else { StatusCode::BAD_REQUEST }, e)
    })?;
    let beams = body.get("beams").and_then(Value::as_u64).map_or(if tm.opus.is_some() { translate_opus::BEAMS } else { 1 }, |b| b.clamp(1, seq2seq::run::MAX_BEAMS as u64) as usize);
    let messages = if let Some(o) = tm.opus {
        vec![translate_opus::message(o, &source, &target, &text, beams).map_err(bad)?]
    } else if tm.seq2seq {
        vec![seq2seq_message(&source, &target, &text, beams).map_err(bad)?]
    } else if tm.afri {
        // a74: the only model with a system message; its thinking is turned off below
        translate_afrislm::messages(&source, &target, &text).map_err(bad)?
    } else if tm.hymt {
        vec![ChatMsg { role: "user".into(), content: translate_hymt::prompt(&source, &target, &text).map_err(bad)? }]
    } else {
        vec![ChatMsg { role: "user".into(), content: build_prompt(&source, &target, &text).map_err(bad)? }]
    };
    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).map(|v| (v as u32).clamp(16, 8192));

    let tr = translator(&st);
    if tr.busy.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return Err((StatusCode::CONFLICT, coded("err_tr_busy", &[], "A translation is already running. Wait for it to finish or cancel it.")));
    }
    let guard = BusyGuard(tr.busy.clone());

    // memory: the same plan as the dedicated embedding model, with the chat model counted only while it holds memory
    let chat_settings = st.settings.read().await.clone();
    let already = tr.loaded.lock().await.as_ref() == Some(&path) && matches!(tr.engine.status().await.state, "ready" | "sleeping" | "starting");
    let mode = if already {
        Mode::Dedicated
    } else {
        let chat_eng = active(&st).await;
        let status = chat_eng.status().await;
        let chat_holds = matches!(status.state, "ready" | "starting");
        let chat_bytes = if chat_holds { chat_settings.model_file(&st.paths).ok().and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len()) } else { 0 };
        let chat_on_gpu = status.message.as_deref().is_some_and(crate::errcode::is_gpu_on);
        let vram_mb = crate::fim::read_vram_mb(crate::fim::gpu_name_from_status(status.message.as_deref()).as_deref()).await;
        let (ram_total_mb, ram_available_mb) = measure_ram();
        memory_mode(&PlanInput { ram_total_mb, ram_available_mb, vram_mb, chat_on_gpu, chat_bytes, embed_bytes: Some(tm.size) }, &tm.name, tm.size).map_err(|e| (StatusCode::CONFLICT, e))?
    };

    let req = ChatRequest {
        messages,
        temperature: Some(0.0),
        max_tokens,
        stop: vec![],
        sampling: if tm.afri { translate_afrislm::sampling() } else { Default::default() },
        images: vec![],
        audios: vec![],
        constraint: None,
    };
    let (tx, mut rx) = mpsc::channel::<Bytes>(64);
    let eng_settings = engine_settings(&chat_settings, &path);
    tokio::spawn(async move {
        let _guard = guard;
        let t0 = Instant::now();
        let ready = tr.engine.status().await.state;
        if !(already && matches!(ready, "ready" | "sleeping")) {
            let _ = tx.send(event(json!({ "buriti_status": "loading" }))).await;
            *tr.loaded.lock().await = None;
            if let Err(e) = tr.engine.start(&eng_settings).await {
                let _ = tx.send(error_event(&coded("err_tr_load_failed", &[&crate::errcode::english(&e)], format!("The translation model could not be loaded: {}", crate::errcode::english(&e))))).await;
                return;
            }
            *tr.loaded.lock().await = Some(path.clone());
            loop {
                let s = tr.engine.status().await;
                match s.state {
                    "ready" => break,
                    "starting" => {}
                    _ => {
                        let en = crate::errcode::english(&s.message.unwrap_or_default());
                        let _ = tx.send(error_event(&coded("err_tr_load_failed", &[&en], format!("The translation model could not be loaded: {en}")))).await;
                        *tr.loaded.lock().await = None;
                        return;
                    }
                }
                if t0.elapsed() > LOAD_TIMEOUT {
                    let _ = tx.send(error_event(&coded("err_tr_load_failed", &["timeout"], "The translation model could not be loaded: timeout"))).await;
                    return;
                }
                tokio::select! {
                    _ = tx.closed() => { if mode == Mode::OnDemand { tr.engine.stop().await; *tr.loaded.lock().await = None; } return; }
                    _ = tokio::time::sleep(Duration::from_millis(100)) => {}
                }
            }
        }
        match tr.engine.chat(req).await {
            Ok(mut s) => loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => break, // the page cancelled: dropping the stream stops the generation
                    item = s.next() => match item {
                        Some(Ok(b)) => { if tx.send(b).await.is_err() { break; } }
                        Some(Err(e)) => { let _ = tx.send(error_event(&e.to_string())).await; break; }
                        None => break,
                    },
                }
            },
            Err(e) => {
                let _ = tx.send(error_event(&e)).await;
            }
        }
        if mode == Mode::OnDemand {
            tr.engine.stop().await;
            *tr.loaded.lock().await = None;
        }
    });
    let body = Body::from_stream(stream::poll_fn(move |cx| rx.poll_recv(cx)).map(Ok::<Bytes, Infallible>));
    Response::builder().header(header::CONTENT_TYPE, "text/event-stream").header(header::CACHE_CONTROL, "no-cache").body(body).map(IntoResponse::into_response).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_is_the_template_instruction() {
        let p = build_prompt("en", "pt-BR", "  Hi  ").unwrap();
        assert!(p.starts_with("You are a professional English (en) to Portuguese (pt-BR) translator."));
        assert!(p.ends_with("into Portuguese:\n\n\nHi"));
        let a = build_prompt("auto", "pt-BR", "Hi").unwrap();
        assert!(a.starts_with("You are a professional translator.") && a.ends_with("into Portuguese (pt-BR):\n\n\nHi"));
        assert!(build_prompt("en", "en", "x").is_err(), "same language");
        assert!(build_prompt("en", "pt-BR", "   ").is_err());
        assert!(build_prompt("en", "pt-BR", &"x".repeat(MAX_CHARS + 1)).is_err());
        assert!(build_prompt("en", "klingon", "x").is_err());
        assert!(build_prompt("auto", "klingon", "x").is_err());
    }

    #[test]
    fn a64_mt_the_plain_text_goes_to_an_encoder_decoder_model() {
        let m = seq2seq_message("auto", "pt-BR", "  Hi. You?  ", 1).unwrap();
        assert_eq!((m.role.as_str(), m.content.as_str()), ("translate:pt-BR:1", "Hi. You?"));
        assert_eq!(seq2seq_message("en", "zh-Hant", "Hi", 4).unwrap().role, "translate:zh-Hant:4");
        let code = |s: &str, t: &str, x: &str| crate::errcode::parse(&seq2seq_message(s, t, x, 1).err().unwrap()).unwrap().0;
        assert_eq!(code("pt-PT", "pt-BR", "Oi"), "err_tr_bad_request", "one tag for both");
        assert_eq!(code("en", "pt-BR", "  "), "err_tr_bad_request");
        assert_eq!(code("en", "pt-BR", &"x".repeat(MAX_CHARS + 1)), "err_tr_bad_request");
        assert!(seq2seq_message("en", "pt", "x", 1).is_ok() && seq2seq_message("pt", "zh", "x", 1).is_ok(), "the plain tag");
        assert_eq!(code("en", "klingon", "x"), "err_tr_lang_model");
        assert_eq!(code("klingon", "en", "x"), "err_tr_lang_model");
        assert_eq!(code("en", "auto", "x"), "err_tr_lang_model");
        assert!(is_madlad_file("madlad400-3b-mt-q8_0.gguf") && is_madlad_file("MADLAD400-7b-MT.Q4.gguf") && !is_madlad_file("madlad.txt") && !is_madlad_file("translategemma-4b.gguf"));
        assert!(crate::catalog::CATALOG.iter().any(|e| is_seq2seq_id(e.id) && e.translation), "the id is the one of the catalog");
    }

    #[test]
    fn memory_rule_resident_tight_or_refused() {
        let base = PlanInput { ram_total_mb: 16_384, ram_available_mb: Some(12_000), vram_mb: None, chat_on_gpu: false, chat_bytes: 1_000_000_000, embed_bytes: None };
        assert_eq!(memory_mode(&base, "TG", 2_500_000_000).unwrap(), Mode::Dedicated, "roomy machine: resident");
        let tight = PlanInput { ram_total_mb: 8_192, ram_available_mb: Some(4_300), chat_bytes: 2_500_000_000, ..base };
        assert_eq!(memory_mode(&tight, "TG", 2_500_000_000).unwrap(), Mode::OnDemand, "tight: loaded per request");
        let small = PlanInput { ram_total_mb: 4_096, ram_available_mb: Some(2_900), chat_bytes: 2_500_000_000, ..base };
        let e = memory_mode(&small, "TG", 2_500_000_000).unwrap_err();
        let (code, args, en) = crate::errcode::parse(&e).unwrap();
        assert_eq!(code, "err_tr_no_ram");
        assert_eq!(args[0], "TG");
        assert!(args[1] == "2.3" && en.contains("2.3 GB"), "the numbers are in the message: {en}");
        // without the chat model in memory the same machine has room again
        let alone = PlanInput { chat_bytes: 0, ram_total_mb: 8_192, ram_available_mb: Some(6_000), ..small };
        assert!(memory_mode(&alone, "TG", 2_500_000_000).is_ok());
    }

    #[test]
    fn engine_settings_drop_what_belongs_to_the_chat() {
        let chat = Settings { model: "chat.gguf".into(), engine_kind: "llama".into(), processor: "gpu".into(), gpu_layers: 20, lora: vec![crate::config::LoraEntry { path: "a".into(), scale: 1.0 }], fim_model: "f.gguf".into(), ..Settings::default() };
        let s = engine_settings(&chat, std::path::Path::new("/m/tg.gguf"));
        assert!(s.model.is_empty() && s.model_path.ends_with("tg.gguf") && s.engine_kind == "native" && s.processor == "cpu");
        assert!(s.gpu_layers == 0 && s.lora.is_empty() && s.fim_model.is_empty() && s.fim_mode == "off");
    }
}
