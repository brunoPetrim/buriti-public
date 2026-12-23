//! `POST /v1/systemone`: typed decisions from a Clef decision model (Cloudflare Clef, Clef-Flash, Clef 2). Fork B of the Clef lot, 2026-12-22.
//!
//! The request and the answer follow the System One shape that Ollama serves at the same path (and that `joint_schema_model.py` of the
//! models answers): `{ "model", "state", "questions": { name: { "type": "noul" | "choice" | "score", "instructions", "criteria" } },
//! "keep_alive" }` and `{ "model", "answers": { name: { "type": ..., "noul" | "choice" + "confidence" + "probabilities" | "score" + "confidence" + "legend" + "probabilities" } }, "usage": { "input_tokens", "output_tokens": 0 } }`.
//! The model does not write text: one forward pass of the backbone gives the hidden states, a small head turns them into one logit per
//! option of every question, and a softmax per question gives the probabilities (`native::clef`, fork A).
//!
//! What is refused instead of ignored (CLAUDE.md): `images` and `videos` (text only in this version), any field that is not in the list
//! below, a question that is not an object, an option text that is not a text. A model that is not a Clef file is a 400, and so is a Clef
//! file whose backbone the own engine does not run: this version has no llama.cpp path for decision models.
//!
//! Like `/v1/rerank` the route is one request at a time, the model is loaded on demand (or kept resident for `keep_alive`) and the chat
//! engine and its model are never touched. Unlike `/v1/rerank` the route is the OWNER's on the network (`lan::ROUTE_CLASSES`): a paired
//! phone does not get a decision model of its own.
//!
//! Planted bugs 10 to 13 of `BURITI_PLANT_A40_CLEFB` live here (the list is at the top of `native/clef/encode.rs`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

use crate::{
    catalog,
    embeddings::{measure_ram, plan, Mode, PlanInput},
    idle::KeepAlive,
    jinja::{from_json_str, Value as JV},
    native::clef::{
        encode::{self, a40_clefb_plant, ClefError, E_CONTEXT, E_IMAGES, E_MODEL_REQUIRED, E_NEEDS_NATIVE, E_NOT_DECISION},
        types::{Encoded, Question, QuestionScores},
    },
    server::{active, Shared},
};

const RESIDENT_IDLE: Duration = Duration::from_secs(600);
/// Fields of the request. `images` is listed to be refused with its own error, not as an unknown field.
const KNOWN: [&str; 6] = ["model", "state", "questions", "images", "videos", "keep_alive"];

// ------------------------------------------------------------------ the request

#[derive(Debug)]
pub struct SystemOneRequest {
    pub model: String,
    /// the state as the model reads it (a text as it is, anything else as sorted compact JSON)
    pub state_text: String,
    /// in the order the client wrote them
    pub questions: Vec<Question>,
    pub keep_alive: Option<KeepAlive>,
}

/// Reads and validates the body. `raw` is the JSON text (the order of the questions and of the criteria comes from it: the project's
/// `serde_json` sorts the keys); `body` is the same document read by `serde_json` (with the `X-Keep-Alive` header already applied).
pub fn parse_request(raw: &str, body: &Value) -> Result<SystemOneRequest, ClefError> {
    let obj = body.as_object().ok_or_else(|| ClefError::bad("The body must be a JSON object."))?;
    if let Some(k) = obj.keys().find(|k| !KNOWN.contains(&k.as_str())) {
        if !a40_clefb_plant(11) {
            return Err(ClefError::bad(format!("Unsupported field in /v1/systemone: `{k}`. Accepted: model, state, questions and keep_alive (`images` is not supported yet).")));
        }
    }
    // text only: refused, never silently dropped
    for field in ["images", "videos"] {
        match obj.get(field) {
            None | Some(Value::Null) => {}
            Some(Value::Array(a)) if a.is_empty() => {}
            Some(Value::Array(_)) if a40_clefb_plant(10) => {}
            Some(Value::Array(_)) => return Err(ClefError::new(E_IMAGES, format!("`{field}` is not supported yet: this version of Buriti reads the state as text only."))),
            Some(_) => return Err(ClefError::bad(format!("`{field}` must be a list."))),
        }
    }
    let model = match obj.get("model") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        Some(Value::String(_)) | None | Some(Value::Null) => return Err(ClefError::new(E_MODEL_REQUIRED, "`model` is required: the name of an installed Clef .gguf file or the id of a Clef model of the catalog.")),
        Some(_) => return Err(ClefError::bad("`model` must be a text.")),
    };
    if !obj.contains_key("state") {
        return Err(ClefError::bad("`state` is required (a text or any JSON value)."));
    }
    let keep_alive = crate::idle::parse_keep_alive(body).map_err(ClefError::bad)?;
    // the second reading keeps the order of the keys
    let root = from_json_str(raw, false).map_err(|e| ClefError::bad(format!("Invalid JSON: {e}")))?;
    let root = match &root {
        JV::Dict(d) => d.borrow(),
        _ => return Err(ClefError::bad("The body must be a JSON object.")),
    };
    let state = root.get("state").ok_or_else(|| ClefError::bad("`state` is required (a text or any JSON value)."))?;
    let state_text = encode::render_value(state)?;
    let questions = match root.get("questions") {
        Some(JV::Dict(q)) => encode::parse_questions(&q.borrow())?,
        Some(_) => return Err(ClefError::bad("`questions` must be an object: the name of each question maps to {type, instructions, criteria}.")),
        None => return Err(ClefError::bad("`questions` is missing: at least one question is required.")),
    };
    Ok(SystemOneRequest { model, state_text, questions, keep_alive })
}

// ------------------------------------------------------------------ which file

/// The model of a request, resolved by the strict name rules of D146: the name of an installed `.gguf` of the models folder or a
/// catalog id. `Err((status, code, message))`.
pub fn resolve_model(models: &Path, name: &str) -> Result<(String, PathBuf), (StatusCode, &'static str, String)> {
    let not_installed = |n: &str| (StatusCode::NOT_FOUND, "model_not_installed", format!("The model `{n}` is not installed. Download it in the Models tab of Buriti."));
    let file = if crate::config::valid_model_name(name) && !crate::hfmodel::folder::is_mlx_name(name) {
        name.to_string()
    } else if let Some(e) = catalog::find(name) {
        e.file.to_string()
    } else {
        return Err((StatusCode::NOT_FOUND, "model_unknown", format!("The model `{name}` does not exist. Use the name of a Clef .gguf file from the models folder or the id of a Clef model of the catalog.")));
    };
    // the exact name as listed: a case-insensitive file system would also open "A.GGUF" for "a.gguf"
    let listed = std::fs::read_dir(models).is_ok_and(|rd| rd.filter_map(|e| e.ok()).any(|e| e.file_name().to_str() == Some(file.as_str())));
    let p = models.join(&file);
    if !listed || !p.is_file() || !crate::config::is_gguf(&p) {
        return Err(not_installed(name));
    }
    Ok((file, p))
}

/// Is this GGUF a decision model? Read from the metadata only: the architecture of the Clef files is `clef`, and a decision model
/// declares its head (`<arch>.decision.type`).
pub fn classify(path: &Path) -> Result<(), ClefError> {
    let g = crate::native::gguf::Gguf::open(path).map_err(|e| ClefError::bad(format!("the file cannot be read: {}", crate::errcode::english(&e))))?;
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("?").to_string();
    let declares = g.meta.keys().any(|k| k.ends_with(".decision.type"));
    if a40_clefb_plant(12) || arch.starts_with("clef") || declares {
        // the own engine must run the backbone of this file
        return join::supported(&g);
    }
    Err(ClefError::new(E_NOT_DECISION, format!("this file is not a decision model (architecture `{arch}`). Use it in /v1/chat/completions; a Clef model has the architecture `clef`.")))
}

// ------------------------------------------------------------------ what the route needs from the engine

/// What the route needs from a loaded decision model. The real one is `join::Native` (fork A's head plus the backbone); the tests use a fake.
pub trait Decider: Send + Sync {
    /// the longest input the backbone accepts
    fn n_ctx(&self) -> usize;
    /// the prompt of the request as ids and spans
    fn encode(&self, state_text: &str, questions: &[Question]) -> Result<Encoded, ClefError>;
    /// the probabilities of every option of every question (one forward pass of the backbone and the head)
    fn decide(&self, enc: &Encoded) -> Result<Vec<QuestionScores>, String>;
}

/// The answer of one request.
#[derive(Debug)]
pub struct Outcome {
    pub answers: serde_json::Map<String, Value>,
    pub input_tokens: usize,
}

#[derive(Debug)]
pub enum RunErr {
    /// the request cannot be served as written (a 400)
    Request(ClefError),
    /// the engine failed (a 502)
    Engine(String),
}

/// Encodes, checks the context, decides and maps the probabilities to the answers. Synchronous: run it inside the engine's thread pool.
pub fn decide_all(dec: &dyn Decider, state_text: &str, questions: &[Question]) -> Result<Outcome, RunErr> {
    let enc = dec.encode(state_text, questions).map_err(RunErr::Request)?;
    if enc.ids.len() > dec.n_ctx() {
        return Err(RunErr::Request(ClefError::new(E_CONTEXT, format!("the input has {} tokens; this model accepts {}. Send a shorter state or fewer questions.", enc.ids.len(), dec.n_ctx()))));
    }
    let scores = dec.decide(&enc).map_err(RunErr::Engine)?;
    let answers = encode::answers(questions, &scores).map_err(RunErr::Engine)?;
    let input_tokens = if a40_clefb_plant(13) { 0 } else { enc.ids.len() };
    Ok(Outcome { answers, input_tokens })
}

/// The body of the answer.
pub fn build_response(model: &str, o: &Outcome) -> Value {
    json!({ "model": model, "answers": o.answers, "usage": { "input_tokens": o.input_tokens, "output_tokens": 0 } })
}

// ------------------------------------------------------------------ the model in memory

struct Loaded {
    dec: Box<dyn Decider>,
    pool: rayon::ThreadPool,
}

static RESIDENT: crate::idle::ResidentSlot<Loaded> = crate::idle::ResidentSlot::new();
/// One decision at a time (the CPU is all used by one).
static GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2)
}

fn load(path: &Path, repack: bool) -> Result<Loaded, String> {
    let dec: Box<dyn Decider> = Box::new(join::load(path, repack)?);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads()).build().map_err(|e| format!("thread pool: {e}"))?;
    Ok(Loaded { dec, pool })
}

/// Decides with the own engine. `keep`: the model stays resident (dropped after the idle time); otherwise it is loaded for this call and
/// dropped after it. `keep_alive`: as in `rerank::run_own_keep` (0 = drop right after the answer, -1 = keep until another request says otherwise).
async fn run_own(path: PathBuf, keep: bool, state_text: String, questions: Vec<Question>, keep_alive: Option<KeepAlive>) -> Result<Outcome, RunErr> {
    let limit = crate::idle::resident_limit(RESIDENT_IDLE, keep_alive);
    let keep = keep && limit != Some(Duration::ZERO);
    let cached = RESIDENT.hit(&path, limit, Instant::now());
    let loaded_now = cached.is_none();
    let m = match cached {
        Some(m) => m,
        None => {
            let p = path.clone();
            let loaded = tokio::task::spawn_blocking(move || load(&p, keep)).await.map_err(|e| RunErr::Engine(format!("decision model: {e}")))?;
            Arc::new(loaded.map_err(RunErr::Engine)?)
        }
    };
    if keep && loaded_now {
        RESIDENT.put(path.clone(), m.clone(), limit, Instant::now());
        tokio::spawn(crate::idle::reap_loop(&RESIDENT, path.clone(), || eprintln!("[systemone] model dropped (idle)")));
    }
    let m2 = m.clone();
    let out = tokio::task::spawn_blocking(move || m2.pool.install(|| decide_all(m2.dec.as_ref(), &state_text, &questions))).await.map_err(|e| RunErr::Engine(format!("decision model: {e}")))?;
    if RESIDENT.finish(&path, limit, Instant::now()) {
        eprintln!("[systemone] model dropped (keep_alive 0)");
    }
    out
}

// ------------------------------------------------------------------ the route

fn api_err(status: StatusCode, kind: &str, code: &str, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": { "message": msg.into(), "type": kind, "param": null, "code": code } }))).into_response()
}

fn clef_err(e: ClefError) -> Response {
    api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.code, e.message)
}

fn run_err(e: RunErr) -> Response {
    match e {
        RunErr::Request(e) => clef_err(e),
        RunErr::Engine(m) => api_err(StatusCode::BAD_GATEWAY, "engine_error", "engine_error", crate::errcode::english(&m)),
    }
}

/// Tests put a fake decision model here: the route then skips the memory plan and the load.
#[cfg(test)]
pub(crate) static TEST_DECIDER: std::sync::Mutex<Option<Arc<dyn Decider>>> = std::sync::Mutex::new(None);

/// `POST /v1/systemone`: the `/v1` middleware (Host and key) has already run.
pub async fn handler(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let text = match std::str::from_utf8(&raw) {
        Ok(t) => t,
        Err(_) => return clef_err(ClefError::bad("The body must be UTF-8 JSON.")),
    };
    let mut body = match serde_json::from_str::<Value>(text) {
        Ok(v) if v.is_object() => v,
        Ok(_) => return clef_err(ClefError::bad("The body must be a JSON object.")),
        Err(e) => return clef_err(ClefError::bad(format!("Invalid JSON: {e}"))),
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return clef_err(ClefError::bad(e));
    }
    let req = match parse_request(text, &body) {
        Ok(r) => r,
        Err(e) => return clef_err(e),
    };
    let (name, path) = match resolve_model(&st.paths.models, &req.model) {
        Ok(x) => x,
        Err((status, code, msg)) => return api_err(status, if status == StatusCode::NOT_FOUND { "model_not_found" } else { "invalid_request_error" }, code, msg),
    };
    if let Err(e) = classify(&path) {
        return clef_err(e);
    }
    #[cfg(test)]
    {
        let fake = TEST_DECIDER.lock().unwrap().clone();
        if let Some(d) = fake {
            let (s, q) = (req.state_text.clone(), req.questions.clone());
            let out = tokio::task::spawn_blocking(move || decide_all(d.as_ref(), &s, &q)).await;
            return match out {
                Ok(Ok(o)) => Json(build_response(&req.model, &o)).into_response(),
                Ok(Err(e)) => run_err(e),
                Err(e) => api_err(StatusCode::BAD_GATEWAY, "engine_error", "engine_error", format!("{e}")),
            };
        }
    }
    // the same memory plan as a dedicated embedding or reranking model; "does not fit" is an error (no chat model fallback here)
    let chat_id_file = st.settings.read().await.model_file(&st.paths).ok();
    let status = active(&st).await.status().await;
    let chat_on_gpu = status.message.as_deref().is_some_and(crate::errcode::is_gpu_on);
    let (ram_total_mb, ram_available_mb) = measure_ram();
    let chat_bytes = chat_id_file.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);
    let vram_mb = crate::fim::read_vram_mb(crate::fim::gpu_name_from_status(status.message.as_deref()).as_deref()).await;
    let p = plan(&PlanInput { ram_total_mb, ram_available_mb, vram_mb, chat_on_gpu, chat_bytes, embed_bytes: std::fs::metadata(&path).ok().map(|m| m.len()) });
    if p.mode == Mode::Shared {
        return api_err(StatusCode::CONFLICT, "insufficient_memory", "insufficient_memory", format!("The decision model `{name}` does not fit in memory right now. {} {}", p.reason, p.recommendation));
    }
    let _gate = GATE.lock().await;
    let t0 = Instant::now();
    let out = match run_own(path, p.mode == Mode::Dedicated, req.state_text, req.questions, req.keep_alive).await {
        Ok(o) => o,
        Err(e) => return run_err(e),
    };
    // the log: how many tokens and how long, never the state or the questions
    eprintln!("[systemone] {} token(s), {} question(s) in {:.1}s", out.input_tokens, out.answers.len(), t0.elapsed().as_secs_f32());
    Json(build_response(&req.model, &out)).into_response()
}

// ================================================================== JOIN WITH FORK A (src/native/clef/mod.rs)
//
// Everything that touches the engine side of the lot is in this module, so the first compile has ONE place to adjust. It uses what fork A
// wrote: `native::clef::ClefModel` (`load(path)`, `tokenizer()`, `model.cfg`, `decide(&Encoded, &AtomicBool)`: the batch prefill of the backbone
// with the hidden vectors of every position, then the head; the `option_ids` of its answer are empty, the order of the options is the one of
// `Question::options`, which `encode::answers` reads by position).
mod join {
    use super::*;
    use crate::native::{clef::ClefModel, gguf::Gguf};
    use std::sync::atomic::AtomicBool;

    pub struct Native {
        m: ClefModel,
    }

    /// Does the own engine run the backbone of this Clef file? Today: architecture `clef` with a Qwen3.5 body (Clef, Clef-Flash). A file whose
    /// backbone is another one (the Qwen4 MoE of Clef 2) gets the 400 `err_clef_needs_native_engine`: this version has no llama.cpp path.
    pub fn supported(g: &Gguf) -> Result<(), ClefError> {
        let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("?");
        let qwen35_body = g.meta.contains_key("clef.ssm.state_size") && g.meta.contains_key("clef.full_attention_interval");
        if arch == "clef" && qwen35_body {
            return Ok(());
        }
        Err(ClefError::new(E_NEEDS_NATIVE, format!("Buriti runs decision models only in its own engine, and the own engine does not run this file yet (architecture `{arch}`, a Qwen3.5 body is needed). The llama.cpp path is not part of this version.")))
    }

    pub fn load(path: &Path, _repack: bool) -> Result<Native, String> {
        Ok(Native { m: ClefModel::load(path)? })
    }

    impl Decider for Native {
        fn n_ctx(&self) -> usize {
            self.m.model.cfg.n_ctx_train
        }

        fn encode(&self, state_text: &str, questions: &[Question]) -> Result<Encoded, ClefError> {
            encode::encode_record(self.m.tokenizer(), state_text, questions, encode::DEFAULT_MAX_LENGTH, None)
        }

        fn decide(&self, enc: &Encoded) -> Result<Vec<QuestionScores>, String> {
            self.m.decide(enc, &AtomicBool::new(false))
        }
    }
}
