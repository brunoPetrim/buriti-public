use std::{path::PathBuf, sync::Arc};

use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Path, Query, Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    attach, catalog,
    config::{Paths, Settings},
    download::Downloads,
    engine::{ChatMsg, ChatRequest, Engine},
    gpu,
    history::{now, Chat, HistoryStore, Message},
};

/// A file of the web interface: the copy compiled into the program, or (development only, `BURITI_WEB_DIR`) the file of that folder, read on every request.
macro_rules! web {
    ($name:literal) => {
        crate::webdev::asset($name, crate::embed::embed_text!("web/", $name))
    };
}

/// Os dois motores disponíveis; só um fica ativo (conforme `Settings::engine_kind`).
pub struct Engines {
    pub llama: Arc<dyn Engine>,
    pub native: Arc<dyn Engine>,
}

impl Engines {
    pub fn get(&self, kind: &str) -> Arc<dyn Engine> {
        if kind == "native" { self.native.clone() } else { self.llama.clone() }
    }
}

pub struct AppState {
    pub paths: Paths,
    pub settings: RwLock<Settings>,
    pub engines: Engines,
    pub history: HistoryStore,
    pub downloads: Arc<Downloads>,
    /// whisper.cpp as an alternative transcription engine (D122)
    pub whisper: Arc<crate::whisper::Whisper>,
    pub token: String,
    /// Chave estável da API compatível com a OpenAI (`/v1`); ver `openai.rs`.
    pub api_key: RwLock<String>,
    pub port: u16,
}

pub type Shared = Arc<AppState>;
type ApiErr = (StatusCode, String);

/// Motor ativo no momento.
pub async fn active(st: &AppState) -> Arc<dyn Engine> {
    let s = st.settings.read().await;
    // llama.cpp while the automatic fall back of the built-in engine is in force for this model (fallback.rs); the saved setting is not touched
    st.engines.get(&crate::fallback::active_kind(&st.engines, &s.engine_kind, &s))
}

/// Planted defects of the NET-11 to NET-14 and SUP-05 fixes (`BURITI_PLANT_A40_NET=<n>`, test builds only; the table is `tools/plants.js`):
///  1 a download keeps writing past the announced size        2 the redirect policy of the generic client lets plain http through
///  3 the redirect policy lets an unknown host through         4 the session token is compared by its prefix only
///  5 `/api/system` shows the local paths to the network       6 the page has no Content-Security-Policy
///  7 `/api/*` has no `Cache-Control: no-store`                8 the nosniff, referrer and frame headers are missing
///  9 `no-store` also lands on routes outside `/api` and on `/v1`   10 the source note of a GGUF model keeps any `page` link
/// 11 the source note of an MLX model keeps any `page` link
#[cfg(test)]
pub(crate) fn a40_plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A40_NET").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn a40_plant(_n: u32) -> bool {
    false
}

/// The text of an error WITHOUT the words the operating system wrote: Rust prints an I/O error as "<text of the OS> (os error N)", and that
/// text comes in the language of the computer (a Windows in Portuguese says it in Portuguese), cannot be translated by the page and may
/// carry a path. Everything from the last ": " before "(os error N)" is replaced by "OS error N"; any other message is unchanged.
pub(crate) fn without_os_text(msg: &str) -> String {
    let Some(at) = msg.find(" (os error ") else { return msg.to_string() };
    let rest = &msg[at + 11..];
    let Some(end) = rest.find(')') else { return msg.to_string() };
    let code = &rest[..end];
    if code.is_empty() || !code.chars().all(|c| c.is_ascii_digit()) {
        return msg.to_string();
    }
    let head = &msg[..at];
    // the OS text is the part after the last ": " of the head (or the whole head when the message is only that text)
    let cut = head.rfind(": ").map(|i| i + 2).unwrap_or(0);
    format!("{}OS error {}{}", &head[..cut], code, &rest[end + 1..])
}

/// A short English description of an I/O error with no OS text: what happened as a kind, and the numeric code when the OS gave one.
pub(crate) fn io_kind_text(e: &std::io::Error) -> String {
    let kind = match e.kind() {
        std::io::ErrorKind::NotFound => "not found",
        std::io::ErrorKind::PermissionDenied => "permission denied",
        std::io::ErrorKind::AlreadyExists => "already exists",
        std::io::ErrorKind::InvalidInput => "invalid input",
        std::io::ErrorKind::TimedOut => "timed out",
        std::io::ErrorKind::OutOfMemory => "out of memory",
        _ => "could not be read",
    };
    match e.raw_os_error() {
        Some(c) => format!("{kind} (OS error {c})"),
        None => kind.to_string(),
    }
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, without_os_text(&e.to_string()))
}
fn err400(e: impl ToString) -> ApiErr {
    (StatusCode::BAD_REQUEST, e.to_string())
}

pub fn router(state: Shared) -> Router {
    router_with(state, true)
}

/// `web = false` (`buriti serve --no-web`, and the throw-away instance of CLI-only mode): only `/api` and `/v1` answer, no page, script or image.
pub fn router_with(state: Shared, web: bool) -> Router {
    let api = Router::new()
        .route("/settings", get(get_settings).put(put_settings))
        .route("/models", get(list_models))
        .route("/disk", get(disk_free))
        .route("/fs", get(fs_list))
        .route("/system", get(system))
        .route("/resources", get(resources))
        .route("/parallel", get(crate::parallel::plan_handler))
        .route("/fit", get(crate::fit_api::handler))
        .route("/fit/speed", get(crate::fit_speed::handler))
        .route("/gpu/test", post(crate::gpu_ui::test_handler))
        .route("/vision", get(vision_caps))
        .route("/audio", get(audio_caps))
        .route("/thinking", get(thinking_caps))
        .route("/catalog", get(catalog_list))
        .route("/catalog/download", post(catalog_download))
        // the model advisor of the Models screen: keywords over the catalog, filtered by memory (`advisor.rs`)
        .route("/advisor", post(crate::advisor::handler))
        .route("/offline-kit", get(crate::offline_kit::handler))
        .route("/engine/download", post(engine_download))
        .route("/engine/cuda", get(cuda_info))
        .route("/engine/cuda/plan", get(cuda_plan))
        .route("/engine/cuda/download", post(cuda_download))
        .route("/engine/cuda/use", post(cuda_use))
        .route("/whisper", get(whisper_info))
        .route("/whisper/download", post(whisper_download))
        .route("/quantize/estimates", get(quantize_estimates))
        .route("/quantize/start", post(quantize_start))
        .route("/quantize/cancel", post(quantize_cancel))
        .route("/convert/estimates", get(convert_estimates))
        .route("/convert/start", post(convert_start))
        .route("/convert/cancel", post(convert_cancel))
        .route("/downloads", get(downloads_list))
        .route("/downloads/cancel", post(downloads_cancel))
        .route("/engine/status", get(engine_status))
        .route("/engine/start", post(engine_start))
        .route("/engine/stop", post(engine_stop))
        // o limite padrão do axum (2 MB) barraria anexos de texto grandes; o servidor checa o contexto depois
        .route("/chat", post(chat).layer(DefaultBodyLimit::max(attach::CHAT_BODY_MAX)))
        .route("/translate", post(crate::translate::handler).layer(DefaultBodyLimit::max(256 * 1024)))
        .route("/translate/models", get(crate::translate::models_handler))
        .merge(crate::translate_opus::routes())
        // the chat's "Transcribe audio" button (A35-DECIDE): the same transcription code as /v1/audio/transcriptions, behind the session token
        .route("/transcribe", post(crate::transcribe::handler).layer(DefaultBodyLimit::max(crate::transcribe::MAX_BODY)))
        // bytes de PDF vão só para este servidor local; o corpo é lido com teto dentro do handler
        .route("/attach/pdf", post(attach_pdf).layer(DefaultBodyLimit::disable()))
        .route("/attach/pdf-page", post(crate::pdf_scan::attach_pdf_page).layer(DefaultBodyLimit::disable()))
        .route("/attach/docx", post(attach_docx).layer(DefaultBodyLimit::disable()))
        .route("/apikey", get(apikey_get).post(apikey_regenerate))
        .route("/update/check", get(update_check))
        .route("/update/apply", post(update_apply))
        .route("/chats", get(chats_list).post(chat_create))
        .route("/chats/{id}", get(chat_get).put(chat_put).delete(chat_delete))
        // saved conversation states (A28): size and "clear all"
        .merge(crate::convstate::routes())
        // rename and import of conversations (a24 x2)
        .merge(crate::import_chats::routes())
        // search in the user's own documents (D104)
        .merge(crate::search::routes())
        // find photos by a text description (ROADMAP 26)
        .merge(crate::photos::routes())
        // importance matrices made by the own engine (A33-IMATRIX)
        .merge(crate::imatrix::api::routes())
        // LoRA adapters (D127)
        .merge(crate::lora_api::routes())
        // one click to connect Claude Code: writes `env` of ~/.claude/settings.json (owner only; A44-CONNECT)
        .merge(crate::connect_api::routes())
        // the plan by measured error of the "make smaller" window (owner only, under /api/quantize; A55-QUANT)
        .merge(crate::quantize_errplan_api::routes())
        // the LoRA trainer: data, estimate, training job, adapters (owner only; A24-LORAP1)
        .merge(crate::lora_train_api::routes())
        .merge(crate::lora_join::routes())
        // named custom models, Modelfile style (loopback only through the network gate; `named_models.rs`)
        .merge(crate::named_models::routes())
        // models of several files and Hugging Face addresses (D131)
        .merge(crate::hf::routes())
        // MLX / Hugging Face model folders (MLX/HF project)
        .merge(crate::mlx_api::routes())
        // presets and folders of conversations (D139)
        .merge(crate::organize_api::routes())
        // certificates, proxy and the connection test (D138)
        .merge(crate::netcfg::routes())
        // loaded models with the time left, server log lines and answer speed (developer panel, keep_alive)
        .merge(crate::devpanel::routes())
        // "Report this problem": redaction, prefilled GitHub issue link, last crash (D143)
        .merge(crate::report::routes())
        // command reference and `ps` of the Buriti CLI (`src/cli/`)
        .merge(crate::cli::routes())
        // access from other computers of the private network: switching it on and off (loopback only; `lan.rs`)
        .merge(crate::lan::routes())
        // link test between two computers of the private network (round trip and throughput; `linktest.rs`)
        .merge(crate::linktest::routes())
        // "Help us": the battery of tests the user runs from the Help screen (`src/helpme/`)
        .merge(crate::helpme::routes())
        // image generation in the own engine: catalog, download, generate, stop, result (`src/imagegen/`)
        .merge(crate::imagegen::api::routes())
        // audio generation (text to speech) in the own engine: models, download, speak, jobs, files (`src/audiogen_api.rs`)
        .merge(crate::audiogen_api::routes())
        // image tools (background removal, upscaling) in the own engine, loopback owner only (`src/imgtools/`)
        .merge(crate::imgtools::api::routes())
        // the speaker models (who spoke when), loopback owner only (`src/diar/`)
        .merge(crate::diar::api::routes())
        // the forecast of a column of a spreadsheet, loopback owner only (`src/forecast/`)
        .merge(crate::forecast::api::routes())
        // video generation in the own engine, loopback owner only (`src/videogen/`)
        .merge(crate::videogen::api::routes())
        // recipes: saved step-by-step workflows, loopback owner only (`src/recipes/`)
        .merge(crate::recipes::api::routes())
        // agent: works in steps with the ticked tools, loopback owner only (`src/agent/`)
        .merge(crate::agent::api::routes())
        // compare two models on the same question, loopback owner only (`src/compare/`)
        .merge(crate::compare::api::routes())
        // memory of the conversation (cache bytes by layer kind) and the expert-load counter, loopback owner only (`src/memory_panel.rs`)
        .merge(crate::memory_panel::routes())
        // what 8-bit floating point would do to the weights of the chosen file, loopback owner only (`src/lowprec/`)
        .merge(crate::lowprec::api::routes())
        // make training data from a model, loopback owner only (`src/distill/`; its routes sit under /api/compare/distill)
        .merge(crate::distill::api::routes())
        // batch job over many prompts (P13, a56), loopback owner only
        .merge(crate::batchjob::api::routes())
        // the optional chat guard (`src/guard/`; its routes sit under /api/compare/guard, loopback owner only)
        .merge(crate::guard::api::routes())
        // spreadsheet questions (src/sheets/, src/sheetq.rs): CSV and XLSX read into a typed table, a safe query run by the program
        .merge(crate::sheets::api::routes())
        // a restricted language for data analysis on an opened table, run in a child process, loopback owner only (`src/interp/`)
        .merge(crate::interp::api::routes())
        // MCP client: servers of tools, off by default, loopback owner only (`src/mcp/`)
        .merge(crate::mcp::api::routes())
        // GRPO: training a small model from rule-based rewards, in a child process, loopback owner only (`src/grpo/`, `src/native/lora_grpo.rs`)
        .merge(crate::grpo::api::routes())
        // a tiny model trained from zero on a text file, in a child process, loopback owner only (`src/tinytrain/api.rs`)
        .merge(crate::tinytrain::api::routes())
        // a model split between computers: the helper side (a paired device may call it) and the owner's Machines routes (loopback only; a23)
        .merge(crate::stage_service::routes())
        .merge(crate::machines_api::routes())
        .merge(crate::autostart::routes())
        .merge(crate::instance::routes())
        .merge(crate::one_time::code_routes())
        // facts the person saved about themselves, loopback owner only (`src/remember/`)
        .merge(crate::remember::api::routes())
        // how the computer is, the last unexpected stop and the gentle mode (owner only; `src/health/`)
        .merge(crate::health::api::routes())
        // the files that programs sent to `/v1/files`: list and delete from Settings (owner only; `v1_files.rs`)
        .merge(crate::v1_files::page_routes())
        // "Answer now": ends the thinking of a chat request that is running (A64)
        .merge(crate::answer_now::routes())
        // the history of runs of this computer (owner only; `runlog.rs`)
        .merge(crate::runlog::routes())
        // the expensive routes: a few at a time, the network apart from the owner (inside the session check; `heavy.rs`)
        .layer(middleware::from_fn_with_state(crate::heavy::shared(), crate::heavy::layer))
        .layer(middleware::from_fn_with_state(state.clone(), guard));

    let app = Router::new()
        .route("/", get(index))
        .route("/lang/{file}", get(crate::page_files::lang))
        .route("/search.js", get(|| async { js(web!("search.js")) }))
        .route("/photos.js", get(|| async { js(web!("photos.js")) }))
        .route("/report.js", get(|| async { js(web!("report.js")) }))
        .route("/organize.js", get(|| async { js(web!("organize.js")) }))
        .route("/markdown.js", get(|| async { js(web!("markdown.js")) }))
        .route("/licence.js", get(|| async { js(web!("licence.js")) }))
        .route("/scores.js", get(|| async { js(web!("scores.js")) }))
        .route("/tried.js", get(|| async { js(web!("tried.js")) }))
        .route("/translate-models.js", get(|| async { js(web!("translate-models.js")) }))
        .route("/opus-mt.js", get(|| async { js(web!("opus-mt.js")) }))
        .route("/memory.js", get(|| async { js(web!("memory.js")) }))
        .route("/lowprec.js", get(|| async { js(web!("lowprec.js")) }))
        .route("/speak.js", get(|| async { js(web!("speak.js")) }))
        .route("/quantize.js", get(|| async { js(web!("quantize.js")) }))
        .route("/qr.js", get(|| async { js(web!("qr.js")) }))
        .route("/lan.js", get(|| async { js(web!("lan.js")) }))
        .route("/linktest.js", get(|| async { js(web!("linktest.js")) }))
        .route("/dev.js", get(|| async { js(web!("dev.js")) }))
        .route("/runlog.js", get(|| async { js(web!("runlog.js")) }))
        .route("/named-models.js", get(|| async { js(web!("named-models.js")) }))
        .route("/transcribe-chat.js", get(|| async { js(web!("transcribe-chat.js")) }))
        .route("/helpme.js", get(|| async { js(web!("helpme.js")) }))
        .route("/imagegen.js", get(|| async { js(web!("imagegen.js")) }))
        .route("/audiogen.js", get(|| async { js(web!("audiogen.js")) }))
        .route("/imgtools.js", get(|| async { js(web!("imgtools.js")) }))
        .route("/diar.js", get(|| async { js(web!("diar.js")) }))
        .route("/imgselect.js", get(|| async { js(web!("imgselect.js")) }))
        .route("/videogen.js", get(|| async { js(web!("videogen.js")) }))
        .route("/videogen-create.js", get(|| async { js(web!("videogen-create.js")) }))
        .route("/recipes-steps.js", get(|| async { js(web!("recipes-steps.js")) }))
        .route("/recipes.js", get(|| async { js(web!("recipes.js")) }))
        .route("/compare.js", get(|| async { js(web!("compare.js")) }))
        .route("/advisor.js", get(|| async { js(web!("advisor.js")) }))
        .route("/sheets.js", get(|| async { js(web!("sheets.js")) }))
        .route("/interp.js", get(|| async { js(web!("interp.js")) }))
        .route("/forecast.js", get(|| async { js(web!("forecast.js")) }))
        .route("/agent.js", get(|| async { js(web!("agent.js")) }))
        .route("/machines.js", get(|| async { js(web!("machines.js")) }))
        .route("/chatio.js", get(|| async { js(web!("chatio.js")) }))
        .route("/lora.js", get(|| async { js(web!("lora.js")) }))
        .route("/distill.js", get(|| async { js(web!("distill.js")) }))
        .route("/batchjob.js", get(|| async { js(web!("batchjob.js")) }))
        .route("/evals.js", get(|| async { js(web!("evals.js")) }))
        .route("/cohere.js", get(|| async { js(web!("cohere.js")) }))
        .route("/qwenasr.js", get(|| async { js(web!("qwenasr.js")) }))
        .route("/tinyasr.js", get(|| async { js(web!("tinyasr.js")) }))
        .route("/guard.js", get(|| async { js(web!("guard.js")) }))
        .route("/teach.js", get(|| async { js(web!("teach.js")) }))
        .route("/remember.js", get(|| async { js(web!("remember.js")) }))
        .route("/health.js", get(|| async { js(web!("health.js")) }))
        .route("/update.js", get(|| async { js(web!("update.js")) }))
        .route("/grpo.js", get(|| async { js(web!("grpo.js")) }))
        .route("/tinytrain.js", get(|| async { js(web!("tinytrain.js")) }))
        .route("/autostart.js", get(|| async { js(web!("autostart.js")) }))
        .route("/api-files.js", get(|| async { js(web!("api-files.js")) }))
        .route("/mcp.js", get(|| async { js(web!("mcp.js")) }))
        .route("/connect.js", get(|| async { js(web!("connect.js")) }))
        .route("/json-answer.js", get(|| async { js(web!("json-answer.js")) }))
        .route("/adapters.js", get(|| async { js(web!("adapters.js")) }))
        .route("/fit-speed.js", get(|| async { js(web!("fit-speed.js")) }))
        .route("/favicon.ico", get(favicon))
        .route("/images/{name}", get(image))
        .nest("/api", api)
        .nest("/v1", crate::openai::router(state.clone()))
        // the Ollama-format API (full `/api/...` paths, its own key guard; `POST /api/chat` comes through `guard` below)
        .merge(crate::ollama::router(state.clone()))
        // numbers for monitoring programs, behind the key of `/v1` (a70)
        .merge(crate::metrics::router(state.clone()))
        // the page changes the one-time code of its address for the session token; no session yet, so it checks for itself (`one_time.rs`)
        .merge(crate::one_time::enter_routes())
        .with_state(state)
        // the page and its scripts: compressed, and "not changed" on the next visit
        .layer(middleware::from_fn(crate::page_files::layer))
        // the source of a run (chat, code, cli, network), decided in one place for every door (`runlog.rs`)
        .layer(middleware::from_fn(crate::runlog::scope_layer))
        .layer(middleware::from_fn(crate::metrics::layer));
    let app = if web { app } else { app.layer(middleware::from_fn(api_only)) };
    // NET-11: the same safety headers on every answer of this router (the network door builds on it, so it gets them too)
    app.layer(middleware::from_fn(security_headers))
}

/// NET-11: the page may load only its own files (the page runs from inline script and style, hence `'unsafe-inline'`; nothing comes from
/// another site, no worker, no frame). Read from `web/index.html` and `web/*.js`: every `fetch` is to `/api`, media are `blob:` URLs, pictures
/// are `/images`, `blob:` or `data:`.
pub(crate) const PAGE_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

/// Which headers an answer for `path` gets. Never overwrites a header the route already set (photos and videos set their own `Cache-Control`
/// and `nosniff`), never touches `/v1` (editors and SDKs), and adds nothing that changes a body, so streams are untouched.
pub(crate) fn apply_security_headers(path: &str, h: &mut HeaderMap) {
    let v1 = path == "/v1" || path.starts_with("/v1/");
    if v1 && !a40_plant(9) {
        return;
    }
    let mut put = |name: header::HeaderName, value: &'static str, overwrite: bool| {
        if overwrite || !h.contains_key(&name) {
            h.insert(name, header::HeaderValue::from_static(value));
        }
    };
    if !a40_plant(8) {
        put(header::X_CONTENT_TYPE_OPTIONS, "nosniff", false);
        put(header::REFERRER_POLICY, "no-referrer", false);
        put(header::X_FRAME_OPTIONS, "DENY", false);
    }
    let api = path == "/api" || path.starts_with("/api/");
    if (api || a40_plant(9)) && !a40_plant(7) {
        put(header::CACHE_CONTROL, "no-store", a40_plant(9));
    }
    if path == "/" && !a40_plant(6) {
        put(header::CONTENT_SECURITY_POLICY, PAGE_CSP, false);
    }
}

async fn security_headers(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let mut resp = next.run(req).await;
    apply_security_headers(&path, resp.headers_mut());
    resp
}

/// Without the web UI: only `/api`, `/v1` and `/metrics` are answered.
async fn api_only(req: Request, next: Next) -> Response {
    let p = req.uri().path();
    if p == "/api" || p.starts_with("/api/") || p == "/v1" || p.starts_with("/v1/") || p == "/metrics" {
        next.run(req).await
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

async fn index() -> Html<String> {
    Html(web!("index.html"))
}

fn js(body: String) -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/javascript; charset=utf-8")], body)
}
// The images are compiled into the program (one executable; `embed.rs`). A fixed list: no path comes from the client.
fn asset(content_type: &'static str, bytes: &'static [u8]) -> Response {
    ([(header::CONTENT_TYPE, content_type), (header::CACHE_CONTROL, "public, max-age=86400")], bytes).into_response()
}

async fn favicon() -> Response {
    asset("image/x-icon", crate::embed::embed_bytes!("web/images/buriti_favicon.ico"))
}

async fn image(Path(name): Path<String>) -> Response {
    match name.as_str() {
        "buriti_logo.png" => asset("image/png", crate::embed::embed_bytes!("web/images/buriti_logo.png")),
        "buriti_logo_dark_mode.png" => asset("image/png", crate::embed::embed_bytes!("web/images/buriti_logo_dark_mode.png")),
        "buriti_icon.png" => asset("image/png", crate::embed::embed_bytes!("web/images/buriti_icon.png")),
        // the animation shown in the chat while the answer has not started (instead of three dots)
        "buriti_thinking.gif" => asset("image/gif", crate::embed::embed_bytes!("web/images/buriti_thinking.gif")),
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

/// NET-13: the session token is compared in constant time (the same helper as the API key and the PIN).
fn token_matches(given: &str, real: &str) -> bool {
    if a40_plant(4) {
        return !given.is_empty() && real.starts_with(given); // planted: any beginning of the token is enough
    }
    crate::lan::ct_eq(given, real)
}

/// Protege a API: Host precisa ser localhost (contra DNS rebinding) e o token
/// de sessão precisa bater (contra outros sites do navegador chamando a API).
async fn guard(State(st): State<Shared>, req: Request, next: Next) -> Response {
    // `POST /api/chat` without the session token is the Ollama API's (it checks the Host and the API key itself)
    if crate::ollama::is_ollama_chat(&req) {
        return crate::ollama::serve_chat(st, req).await;
    }
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .map(|h| {
            let h = h.to_ascii_lowercase();
            h == format!("127.0.0.1:{}", st.port) || h == format!("localhost:{}", st.port)
        })
        .unwrap_or(false);
    let token_ok = req
        .headers()
        .get("x-buriti-token")
        .and_then(|h| h.to_str().ok())
        .map(|t| token_matches(t, &st.token))
        .unwrap_or(false);
    if !host_ok || !token_ok {
        return (StatusCode::UNAUTHORIZED, "unauthorized").into_response();
    }
    next.run(req).await
}

// ------------------------------------------------------------- configurações

async fn get_settings(State(st): State<Shared>, headers: HeaderMap) -> Json<Settings> {
    Json(settings_view(st.settings.read().await.clone(), crate::lan::from_network(&headers)))
}

/// What a device of the network sees of the settings: a model is named by its file, not by the folders of this computer (NET-13). The
/// owner sees them as they are.
pub(crate) fn settings_view(mut s: Settings, from_network: bool) -> Settings {
    if from_network && !crate::hardening::plant_a63(7) {
        for p in [&mut s.model_path, &mut s.draft_model, &mut s.fim_model_path, &mut s.guard_model] {
            *p = last_part(p);
        }
        for l in s.lora.iter_mut() {
            l.path = last_part(&l.path);
        }
    }
    s
}

/// The last part of a path of any system.
fn last_part(p: &str) -> String {
    p.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or("").to_string()
}

pub(crate) async fn put_settings(State(st): State<Shared>, Json(new): Json<Settings>) -> Result<Json<Value>, ApiErr> {
    crate::v1_files::check_days(new.api_file_days).map_err(err400)?;
    let mut new = new.sanitize().map_err(err400)?;
    crate::hfmodel::gate::check_settings(&new, &st.paths).map_err(err400)?;
    // An MLX model folder only runs in the own engine: switch to it instead of failing at start (MLX plan, T6).
    crate::hfmodel::gate::use_native_for(&mut new);
    // the record of the tray language and of start with the system belongs to their own routes: a page loaded earlier must not undo it
    {
        let cur = st.settings.read().await;
        new.ui_lang = cur.ui_lang.clone();
        new.autostart = cur.autostart;
        new.remember = cur.remember; // the switch of the saved facts has a route of its own (`remember/api.rs`)
        (new.health_recorder, new.gentle) = (cur.health_recorder, cur.gentle); // and these two (`health/api.rs`)
    }
    st.paths.save_settings(&new).map_err(err500)?;
    let old = std::mem::replace(&mut *st.settings.write().await, new.clone());
    // the switch of the run log follows the setting (only when it changed: a save that does not touch it leaves the log as it is)
    if old.run_log != new.run_log {
        crate::runlog::set_enabled(new.run_log);
    }
    // the extra resident models start again on demand, with the new settings
    crate::resident::unload_all(&st).await;

    // Se o motor estava ativo, reinicia com a nova configuração (trocando de motor, se for o caso).
    let old_engine = st.engines.get(&old.engine_kind);
    // the engine that serves now may be llama.cpp through the automatic fall back: it counts as active, and `fallback::start` decides again
    let was_active = old_engine.status().await.state != "stopped" || crate::fallback::active_kind(&st.engines, &old.engine_kind, &old) == "llama";
    if old.engine_kind != new.engine_kind {
        old_engine.stop().await;
    }
    let mut restarted = false;
    let mut message = None;
    if was_active {
        match crate::fallback::start(&st.engines, &st.paths, &new).await {
            Ok(()) => restarted = true,
            Err(e) => message = Some(e),
        }
    } else {
        crate::fallback::clear(&st.engines);
    }
    Ok(Json(json!({ "settings": new, "restarted": restarted, "message": message })))
}

async fn list_models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let mut models = Vec::new();
    let fit_ctx = crate::fit_api::context(&st, &Default::default()).await;
    let mut rd = tokio::fs::read_dir(&st.paths.models).await.map_err(err500)?;
    while let Some(e) = rd.next_entry().await.map_err(err500)? {
        let name = e.file_name().to_string_lossy().to_string();
        if name.to_ascii_lowercase().ends_with(".gguf") {
            let mut size = e.metadata().await.map(|m| m.len()).unwrap_or(0);
            let embedding = catalog::CATALOG.iter().any(|e| e.embedding && e.file == name);
            // a split model (D131) is listed ONCE, by its first shard, with the total size, and only when every shard is there
            let mut parts = 1;
            if crate::split::is_later_shard(&name) {
                continue;
            }
            if crate::split::is_first(&name) {
                match crate::split::group_in(&st.paths.models, &name) {
                    Some((n, total)) => (parts, size) = (n, total),
                    None => continue,
                }
            }
            let source = crate::hf::read_source(&st.paths.models, &name);
            let fit = fit_ctx.file_json(&st.paths.models.join(&name), &st.paths);
            // made by Buriti's own quantizer? (the header says so; read once per file and time, then remembered)
            let qpath = st.paths.models.join(&name);
            // made by "Join into one file"? (the same header)
            let (quantized, joined) = tokio::task::spawn_blocking(move || (crate::download::quantize_job::provenance_cached(&qpath), crate::download::quantize_job::joined_cached(&qpath))).await.unwrap_or_default();
            models.push(json!({ "name": name, "size": size, "embedding": embedding, "parts": parts, "source": source, "fit": fit, "quantized": quantized, "joined": joined }));
        }
    }
    models.extend(crate::hfmodel::folder::list_installed(&st.paths)); // MLX/HF model folders
    models.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    // the free space of the disk of the models folder (shown beside the title of the catalog); null = unknown
    let models_dir = st.paths.models.clone();
    let free = tokio::task::spawn_blocking(move || crate::download::quantize_job::free_disk_space(&models_dir)).await.ok().flatten();
    let mut out = json!({ "dir": st.paths.models.display().to_string(), "models": models, "free_bytes": free });
    hide_owner_paths(&mut out, crate::lan::from_network(&headers));
    Ok(Json(out))
}

/// The free space of the disk of the models folder (the page shows it beside the title of the catalog and asks again when a download ends); null = unknown.
async fn disk_free(State(st): State<Shared>) -> Json<Value> {
    let models_dir = st.paths.models.clone();
    let free = tokio::task::spawn_blocking(move || crate::download::quantize_job::free_disk_space(&models_dir)).await.ok().flatten();
    Json(json!({ "free_bytes": free }))
}

async fn system(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    let (legacy, adapters) = tokio::join!(gpu::detect(), gpu::discover_isolated());
    let gpus = gpu::merge(legacy, adapters);
    let adapters_json = crate::gpu_ui::adapters_json(&adapters.adapters, &gpus);
    let bin = st.paths.engine_binary();
    let engine_name = active(&st).await.name();
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let mut out = json!({
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "windows": cfg!(windows),
        "cpu_threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "ram_mb": sys.total_memory() / 1_048_576,
        "gpus": gpus,
        "gpu_adapters": adapters_json,
        "gpu_note": adapters.reason,
        "engine_name": engine_name,
        "engine_found": bin.is_file(),
        "engine_path": bin.display().to_string(),
        "data_dir": st.paths.home.display().to_string(),
        "key_file": st.paths.key_file().display().to_string(),
        "mlx_supported": crate::hfmodel::gate::mlx_supported(),
        "mlx_reason_code": crate::hfmodel::gate::reason_code(),
    });
    hide_owner_paths(&mut out, crate::lan::from_network(&headers));
    Json(out)
}

/// NET-13: where the data, the key and the engine live on this computer is for its owner; a device of the network does not get it.
pub(crate) fn hide_owner_paths(out: &mut Value, from_network: bool) {
    if from_network && !a40_plant(5) {
        if let Some(o) = out.as_object_mut() {
            for k in ["data_dir", "key_file", "engine_path", "dir"] {
                o.remove(k);
            }
        }
    }
}

// ------------------------------------------- navegador de arquivos (sem upload)

/// Memory right now (D85): the machine's and Buriti's own (plus the llama.cpp process, when there is one), and what the
/// idle unload does with the saved settings.
async fn resources(State(st): State<Shared>) -> Json<Value> {
    let engine = active(&st).await;
    let mut pids = vec![sysinfo::Pid::from_u32(std::process::id())];
    pids.extend(engine.child_pid().await.map(sysinfo::Pid::from_u32));
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
    let app: u64 = pids.iter().filter_map(|p| sys.process(*p)).map(|p| p.memory()).sum();
    let s = st.settings.read().await.clone();
    let model_bytes = s.model_file(&st.paths).ok().map(|p| crate::hfmodel::folder::bytes_of(&p)).unwrap_or(0);
    let total_mb = sys.total_memory() / 1_048_576;
    Json(json!({
        "ram_total_mb": total_mb,
        "ram_used_mb": total_mb.saturating_sub(crate::memavail::reading_bytes(&sys) / 1_048_576),
        "app_mb": app / 1_048_576,
        "idle_auto_minutes": crate::idle::idle_minutes("auto", total_mb, model_bytes),
    }))
}

#[derive(Deserialize)]
struct FsQuery {
    path: Option<String>,
    /// "docs" lists the files document search can read instead of .gguf models (D104)
    kind: Option<String>,
}

/// Lista pastas e arquivos .gguf do disco local para o usuário apontar um modelo.
/// Nada é lido nem enviado: só nomes. O arquivo escolhido é usado onde está.
async fn fs_list(Query(q): Query<FsQuery>) -> Result<Json<Value>, ApiErr> {
    let path = q.path.unwrap_or_default();
    let docs = q.kind.as_deref() == Some("docs");
    let table = q.kind.as_deref() == Some("table");
    let adapter = q.kind.as_deref() == Some("adapter");
    let images = q.kind.as_deref() == Some("images"); // PNG and JPEG files (the image tools, a56)
    let audio = q.kind.as_deref() == Some("audio"); // WAV recordings (the recipes, a63)
    tokio::task::spawn_blocking(move || fs_list_blocking(&path, docs, table, adapter, images, audio))
        .await
        .map_err(err500)?
        .map(Json)
        .map_err(err400)
}

/// `adapter`: the files of a LoRA adapter, a llama.cpp `.gguf` or a PEFT `.safetensors` (D507).
fn fs_list_blocking(path: &str, docs: bool, table: bool, adapter: bool, images: bool, audio: bool) -> Result<Value, String> {
    let mut entries: Vec<Value> = Vec::new();

    if path.is_empty() {
        // Visão inicial: atalhos + raízes (unidades no Windows, "/" nos demais).
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
        if let Some(h) = &home {
            for sub in ["", "Downloads", "Documents", "Desktop"] {
                let p = if sub.is_empty() { h.clone() } else { h.join(sub) };
                if p.is_dir() {
                    let name = if sub.is_empty() { "~".to_string() } else { sub.to_string() };
                    entries.push(json!({ "name": name, "path": p.display().to_string(), "dir": true }));
                }
            }
        }
        if cfg!(windows) {
            for l in b'A'..=b'Z' {
                let root = format!("{}:\\", l as char);
                if std::path::Path::new(&root).exists() {
                    entries.push(json!({ "name": root.clone(), "path": root, "dir": true }));
                }
            }
        } else {
            entries.push(json!({ "name": "/", "path": "/", "dir": true }));
        }
        return Ok(json!({ "path": "", "parent": null, "entries": entries }));
    }

    let p = std::path::Path::new(path);
    crate::fsafe::local_abs_path(p)?; // NET-07: before any file-system call on the path
    if !p.is_absolute() || !p.is_dir() {
        return Err(crate::errcode::coded("err_bad_folder", &[], "Invalid folder."));
    }
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for e in std::fs::read_dir(p).map_err(|e| io_kind_text(&e))?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = e.metadata() else { continue };
        let full = e.path().display().to_string();
        if meta.is_dir() {
            dirs.push(json!({ "name": name, "path": full, "dir": true }));
        } else if if audio { name.to_ascii_lowercase().ends_with(".wav") } else if images { [".png", ".jpg", ".jpeg"].iter().any(|e| name.to_ascii_lowercase().ends_with(e)) } else if table { [".csv", ".tsv", ".txt", ".xlsx"].iter().any(|e| name.to_ascii_lowercase().ends_with(e)) } else if adapter { name.to_ascii_lowercase().ends_with(".gguf") || name.to_ascii_lowercase().ends_with(".safetensors") } else if docs { crate::search::walk::kind_of(&name).is_some() } else { name.to_ascii_lowercase().ends_with(".gguf") } {
            files.push(json!({ "name": name, "path": full, "dir": false, "size": meta.len() }));
        }
    }
    let key = |v: &Value| v["name"].as_str().unwrap_or("").to_lowercase();
    dirs.sort_by_key(key);
    files.sort_by_key(key);
    entries.extend(dirs);
    entries.extend(files);
    entries.truncate(3000);
    let parent = p.parent().map(|x| x.display().to_string()).unwrap_or_default(); // "" = voltar às raízes
    Ok(json!({ "path": path, "parent": parent, "entries": entries }))
}

// ------------------------------------------------------- catálogo e downloads

/// O que o motor ativo faz com imagens (`null` = nada); a interface só deixa preparar a imagem se houver visão.
async fn vision_caps(State(st): State<Shared>) -> Json<Value> {
    match active(&st).await.vision() {
        Some(c) => Json(json!({ "tile": c.tile, "per_tile": c.per_tile, "max_grid": c.max_grid, "longest_edge": c.longest_edge,
            "fit": c.fit.map(|f| json!({ "factor": f.factor, "min_pixels": f.min_pixels, "max_pixels": f.max_pixels })) })),
        None => Json(Value::Null),
    }
}

/// D173: whether the loaded model has a thinking on/off switch; the UI shows its checkbox only when `switch` is true.
async fn thinking_caps(State(st): State<Shared>) -> Json<Value> {
    let e = active(&st).await;
    Json(json!({ "switch": e.thinking_switch(), "limit": e.thinking_limit(), "default": e.thinking_default() }))
}

/// What the active engine does with audio (`null` = nothing); the UI only prepares an audio when this is set.
async fn audio_caps(State(st): State<Shared>) -> Json<Value> {
    match active(&st).await.audio() {
        Some(c) => Json(json!({
            "chunk_seconds": c.chunk_seconds, "tokens_per_chunk": c.tokens_per_chunk, "languages": c.languages,
            "max_seconds": crate::audio::MAX_SECONDS,
        })),
        None => Json(Value::Null),
    }
}

async fn catalog_list(State(st): State<Shared>) -> Json<Value> {
    let fit_ctx = crate::fit_api::context(&st, &Default::default()).await;
    let entries: Vec<Value> = catalog::CATALOG
        .iter()
        .map(|e| {
            json!({
                "id": e.id, "name": e.name, "desc": e.desc, "file": e.file,
                "size": e.size, "min_ram_gb": e.min_ram_gb, "native": e.native, "native_state": catalog::native_state(e),
                "provider": e.provider, "released": e.released, "params": e.params, "ctx_k": e.ctx_k,
                "license": e.license, "non_commercial": e.non_commercial, "langs": e.langs, "english_best": e.english_best, "thinking": e.thinking, "coding": e.coding, "embedding": e.embedding, "rerank": e.rerank, "translation": e.translation, "decision": e.decision,
                "installed": catalog::is_installed(&st.paths.models, e),
                "parts": catalog::part_count(e),
                "vision": catalog::mmproj_for(e.id).is_some_and(|m| !m.hears_audio()),
                "audio": catalog::mmproj_for(e.id).is_some_and(|m| m.hears_audio()),
                "audio_languages": catalog::mmproj_for(e.id).map_or(&[][..], |m| m.audio_languages),
                "mmproj_size": catalog::mmproj_for(e.id).map_or(0, |m| m.size),
                "fit": fit_ctx.catalog_json(e, &st.paths),
                "tried": catalog::tried_for(e.id),
            })
        })
        .collect();
    Json(json!({ "entries": entries }))
}

#[derive(Deserialize)]
struct IdBody {
    id: String,
}
#[derive(Deserialize)]
struct BackendBody {
    backend: String,
}

async fn catalog_download(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let entry = catalog::find(&b.id).ok_or((StatusCode::NOT_FOUND, "unknown model".to_string()))?;
    st.downloads.start_model(st.paths.clone(), entry).map_err(err400)?;
    Ok(Json(json!({ "ok": true })))
}

async fn engine_download(State(st): State<Shared>, Json(b): Json<BackendBody>) -> Result<Json<Value>, ApiErr> {
    st.downloads.start_engine(st.paths.clone(), b.backend).map_err(err400)?;
    Ok(Json(json!({ "ok": true })))
}

// ---- the CUDA package of llama.cpp (D133)

#[derive(Deserialize)]
struct CudaBody {
    #[serde(default)]
    version: String,
}

/// State of the CUDA package for Settings: local files and the GPU discovery only (no network, nothing of NVIDIA is run).
async fn cuda_info(State(st): State<Shared>) -> Json<Value> {
    let d = gpu::discover_isolated().await;
    let chosen = st.settings.read().await.cuda_version.clone();
    Json(crate::download::cuda::describe(&st.paths, &d.adapters, crate::download::cuda::Plat::this(), &chosen))
}

/// The release that would be downloaded and its sizes (asks GitHub).
async fn cuda_plan(State(st): State<Shared>, Query(q): Query<CudaBody>) -> Result<Json<Value>, ApiErr> {
    use crate::download::cuda;
    let plat = cuda::Plat::this().ok_or_else(|| err400(cuda::unsupported()))?;
    let d = gpu::discover_isolated().await;
    let major = cuda::resolve_major(&q.version, plat, &cuda::nvidia_of(&d.adapters)).map_err(err400)?;
    let pick = st.downloads.cuda_plan(major, plat, cuda::CUDA_RELEASES_URL).await.map_err(err400)?;
    Ok(Json(cuda::plan_json(&pick)))
}

async fn cuda_download(State(st): State<Shared>, Json(b): Json<CudaBody>) -> Result<Json<Value>, ApiErr> {
    use crate::download::cuda;
    let plat = cuda::Plat::this().ok_or_else(|| err400(cuda::unsupported()))?;
    let d = gpu::discover_isolated().await;
    let major = cuda::resolve_major(&b.version, plat, &cuda::nvidia_of(&d.adapters)).map_err(err400)?;
    // the running server may hold files of the package that is about to be replaced
    if st.paths.cuda_active() {
        st.engines.llama.stop().await;
    }
    st.downloads.start_cuda(st.paths.clone(), major).map_err(err400)?;
    Ok(Json(json!({ "ok": true, "major": major })))
}

#[derive(Deserialize)]
struct CudaUseBody {
    /// "cuda" or "default" (the CPU or Vulkan package)
    backend: String,
}

/// Switches between the CUDA package and the default one without downloading anything; the engine is stopped (the user starts it again).
async fn cuda_use(State(st): State<Shared>, Json(b): Json<CudaUseBody>) -> Result<Json<Value>, ApiErr> {
    let which = match b.backend.as_str() {
        "cuda" | "default" => b.backend.as_str(),
        _ => return Err(err400(crate::errcode::coded("err_bad_backend", &[], "invalid backend"))),
    };
    if which == "cuda" && crate::config::find_file_pub(&st.paths.cuda_engine_dir(), if cfg!(windows) { "llama-server.exe" } else { "llama-server" }, 3).is_none() {
        return Err(err400(crate::errcode::coded("err_cuda_not_installed", &[], "The CUDA package is not installed.")));
    }
    st.engines.llama.stop().await;
    crate::download::cuda::write_backend(&st.paths, which).map_err(err500)?;
    Ok(Json(json!({ "ok": true })))
}

/// State of the Whisper engine for the Settings screen: is it offered here, is the package there, which models are installed.
async fn whisper_info(State(st): State<Shared>) -> Json<Value> {
    let s = st.settings.read().await.clone();
    let dir = st.paths.whisper_models_dir();
    let list: Vec<Value> = crate::whisper::models::MODELS
        .iter()
        .map(|m| json!({ "id": m.id, "file": m.file, "size": m.size, "installed": dir.join(m.file).is_file() }))
        .collect();
    Json(json!({
        // the built-in engine runs on every system the app does: "supported" is about Whisper, "server_supported" about the whisper.cpp package
        "supported": true,
        "server_supported": crate::whisper::this_asset().is_some(),
        "native_loaded": st.whisper.native_loaded(),
        "whisper_engine": s.whisper_engine,
        "installed": st.paths.whisper_binary().is_file(),
        "running": st.whisper.is_running(),
        "models": list,
        "engine": s.transcribe_engine,
        "model": s.whisper_model,
        "vad": { "size": crate::vad::MODEL.size, "installed": dir.join(crate::vad::MODEL.file).is_file() },
        "cohere": crate::whisper::cohere::info(&st.paths.models),
        "qwen_asr": crate::whisper::qwen_asr::info(&st.paths.models),
        "tinyasr": crate::whisper::tinyasr::info(&st.paths.models),
    }))
}

#[derive(Deserialize)]
struct WhisperDl {
    /// "engine", "vad" (the voice detection file), "cohere" (Cohere Transcribe) or the id of a Qwen3-ASR or Whisper model
    what: String,
}

async fn whisper_download(State(st): State<Shared>, Json(b): Json<WhisperDl>) -> Result<Json<Value>, ApiErr> {
    if b.what == "engine" {
        st.whisper.stop().await; // the files are replaced: a running server would lock them on Windows
        st.downloads.start_whisper_engine(st.paths.clone()).map_err(err400)?;
    } else if b.what == crate::whisper::cohere::ENGINE {
        crate::whisper::cohere::start_download(&st).map_err(err400)?;
    } else if let Some(m) = crate::whisper::qwen_asr::find(&b.what) {
        m.start_download(&st).map_err(err400)?;
    } else if b.what == crate::whisper::tinyasr::ENGINE {
        crate::whisper::tinyasr::start_download(&st).map_err(err400)?;
    } else if b.what == crate::vad::MODEL.id {
        st.downloads.start_whisper_model(st.paths.clone(), &crate::vad::MODEL).map_err(err400)?;
    } else {
        let m = crate::whisper::models::find(&b.what).ok_or_else(|| err400(crate::errcode::coded("err_whisper_bad_model", &[], "Unknown Whisper model.")))?;
        st.downloads.start_whisper_model(st.paths.clone(), m).map_err(err400)?;
    }
    Ok(Json(json!({ "ok": true })))
}

async fn downloads_list(State(st): State<Shared>) -> Json<Value> {
    Json(json!(st.downloads.list()))
}

async fn downloads_cancel(State(st): State<Shared>, Json(b): Json<IdBody>) -> Json<Value> {
    st.downloads.cancel(&b.id);
    Json(json!({ "ok": true }))
}

// ------------------------------------------------- make a model smaller (D124)

#[derive(Deserialize)]
struct QuantQuery {
    /// a .gguf of the models folder (plain name) ...
    model: Option<String>,
    /// ... or a local file (absolute path); exactly one of them
    path: Option<String>,
    /// comma list of per-tensor choices (`output=Q8_0,token_embd=Q8_0`); only the quantize estimates read it
    overrides: Option<String>,
}

/// Exact output size, warnings and free space for every format offered for one model. Reads only the header.
async fn quantize_estimates(State(st): State<Shared>, Query(q): Query<QuantQuery>) -> Result<Json<Value>, ApiErr> {
    let src = crate::download::quantize_job::resolve_source(&st.paths, q.model.as_deref(), q.path.as_deref()).map_err(err400)?;
    let overrides = crate::download::quantize_job::parse_overrides_param(q.overrides.as_deref().unwrap_or("")).map_err(err400)?;
    let (free_fn, models) = (st.downloads.free_space_fn(), st.paths.models.clone());
    tokio::task::spawn_blocking(move || {
        let free = if models.is_dir() { free_fn(&models) } else { None };
        crate::download::quantize_job::describe(&src, free, &overrides)
    })
    .await
    .map_err(err500)?
    .map(Json)
    .map_err(err400)
}

#[derive(Deserialize)]
struct QuantStart {
    model: Option<String>,
    path: Option<String>,
    /// "Q8_0", "Q5_K_M", ... (never a path: the output goes to the models folder under a name chosen here)
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    allow_requantize: bool,
    /// per-tensor choices, each `target=TYPE` (`output=Q8_0`, `name:blk.0.ffn_down=Q6_K`)
    #[serde(default)]
    overrides: Vec<String>,
    /// the name of an importance matrix of `GET /api/imatrix`; empty = none
    #[serde(default)]
    imatrix: String,
}

/// Starts the conversion and answers at once; progress is in `/api/downloads` under the returned id.
async fn quantize_start(State(st): State<Shared>, Json(b): Json<QuantStart>) -> Result<Json<Value>, ApiErr> {
    let q = crate::quantize::QType::parse(&b.kind).map_err(err400)?;
    let src = crate::download::quantize_job::resolve_source(&st.paths, b.model.as_deref(), b.path.as_deref()).map_err(err400)?;
    let (paths, free_fn) = (st.paths.clone(), st.downloads.free_space_fn());
    let allow = b.allow_requantize;
    let overrides = crate::download::quantize_job::parse_overrides(&b.overrides).map_err(err400)?;
    let imatrix = b.imatrix.clone();
    let prep = tokio::task::spawn_blocking(move || crate::download::quantize_job::prepare(&paths, src, q, allow, overrides, &imatrix, &*free_fn)).await.map_err(err500)?.map_err(err400)?;
    let out = prep.out_name.clone();
    let threads = st.settings.read().await.threads as usize;
    let (id, seq) = st.downloads.start_quantize(prep, q, allow, threads).map_err(|e| (StatusCode::CONFLICT, e))?;
    Ok(Json(json!({ "ok": true, "id": id, "seq": seq, "output": out })))
}

async fn quantize_cancel(State(st): State<Shared>) -> Json<Value> {
    st.downloads.cancel_quantize();
    Json(json!({ "ok": true }))
}

// ------------------------------------------------------- Hugging Face folder -> GGUF (D151)

/// Sizes and free space for every output type of a float model folder (`model` = "mlx/<id>" or `path` = absolute folder).
async fn convert_estimates(State(st): State<Shared>, Query(q): Query<QuantQuery>) -> Result<Json<Value>, ApiErr> {
    let dir = crate::download::convert_job::resolve_folder(&st.paths, q.model.as_deref(), q.path.as_deref()).map_err(err400)?;
    let (free_fn, models) = (st.downloads.free_space_fn(), st.paths.models.clone());
    tokio::task::spawn_blocking(move || {
        let free = if models.is_dir() { free_fn(&models) } else { None };
        crate::download::convert_job::describe(&dir, free)
    })
    .await
    .map_err(err500)?
    .map(Json)
    .map_err(err400)
}

#[derive(Deserialize)]
struct ConvertStart {
    model: Option<String>,
    path: Option<String>,
    /// "keep", "F16", "BF16", "F32" or a quantizer type ("Q8_0", "Q4_K_M", ...); never an output path
    #[serde(rename = "type")]
    kind: String,
}

async fn convert_start(State(st): State<Shared>, Json(b): Json<ConvertStart>) -> Result<Json<Value>, ApiErr> {
    let target = crate::hfmodel::arch::convert::Target::parse(&b.kind).map_err(err400)?;
    let dir = crate::download::convert_job::resolve_folder(&st.paths, b.model.as_deref(), b.path.as_deref()).map_err(err400)?;
    let (paths, free_fn) = (st.paths.clone(), st.downloads.free_space_fn());
    let prep = tokio::task::spawn_blocking(move || crate::download::convert_job::prepare(&paths, dir, target, &*free_fn)).await.map_err(err500)?.map_err(err400)?;
    let out = prep.out_name.clone();
    let threads = st.settings.read().await.threads as usize;
    let (id, seq) = st.downloads.start_convert(prep, threads).map_err(|e| (StatusCode::CONFLICT, e))?;
    Ok(Json(json!({ "ok": true, "id": id, "seq": seq, "output": out })))
}

async fn convert_cancel(State(st): State<Shared>) -> Json<Value> {
    st.downloads.cancel_convert();
    Json(json!({ "ok": true }))
}

// --------------------------------------------------------------------- motor

async fn engine_status(State(st): State<Shared>) -> Json<Value> {
    let status = active(&st).await.status().await;
    let mut v = crate::fallback::merge_status(&st.engines, &*st.settings.read().await, status);
    // which engine serves the model now ("native" = Buriti's own engine, "llama" = llama.cpp, also while it stands in for the own engine): the page
    // names it in the status tooltip and under each answer, so nobody has to guess after switching
    let kind = {
        let s = st.settings.read().await;
        crate::fallback::active_kind(&st.engines, &s.engine_kind, &s)
    };
    v["engine"] = serde_json::json!(kind);
    Json(v)
}

async fn engine_start(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let s = st.settings.read().await.clone();
    // starts the saved engine (releasing the other one first); the built-in engine falls back to llama.cpp, visibly, for a model it cannot run
    crate::resident::unload_all(&st).await;
    crate::fallback::start(&st.engines, &st.paths, &s).await.map_err(err400)?;
    Ok(Json(json!({ "ok": true })))
}

async fn engine_stop(State(st): State<Shared>) -> Json<Value> {
    crate::fallback::clear(&st.engines);
    crate::resident::unload_all(&st).await;
    st.engines.llama.stop().await;
    st.engines.native.stop().await;
    Json(json!({ "ok": true }))
}

/// Encaminha o chat ao motor ativo com streaming (SSE), repassando só campos conhecidos.
async fn chat(State(st): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Result<Response, ApiErr> {
    let engine = active(&st).await;
    engine.wake().await.map_err(err400)?;
    if engine.status().await.state != "ready" {
        return Err((StatusCode::CONFLICT, crate::errcode::coded("err_engine_not_ready", &[], "The engine is not ready.")));
    }
    let messages: Vec<ChatMsg> = serde_json::from_value(body.get("messages").cloned().unwrap_or(json!([])))
        .map_err(|e| err400(crate::errcode::coded("err_bad_messages", &[&e.to_string()], format!("invalid messages: {e}"))))?;
    if messages.is_empty() || messages.iter().any(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant")) {
        return Err(err400(crate::errcode::coded("err_empty_messages", &[], "empty messages or a message with an invalid role")));
    }
    let raw = body.get("messages").unwrap_or(&Value::Null);
    let images = crate::image::parse_request_images(raw, engine.vision()).map_err(err400)?;
    let audio_caps = engine.audio();
    let audios = crate::audio::parse_request_audios(raw, audio_caps.as_ref()).map_err(err400)?;
    // rede de segurança: anexos grandes não podem estourar o contexto configurado
    let audio_tokens = audio_caps.map_or(0, |c| audios.iter().map(|a| c.tokens(a.samples.len())).sum());
    attach::check_context(&messages, st.settings.read().await.ctx_size, audio_tokens).map_err(err400)?;
    // A64: the facts the person saved about themselves, only when that is on, for the owner, and asked for by the page
    let media = (!images.is_empty() || !audios.is_empty()).then_some(audio_tokens);
    let (messages, facts) = crate::remember::api::add(&st, &headers, &body, &engine, messages, media).await;
    // D234: what happens when the conversation does not fit (images and audio keep the size check above)
    let (messages, dropped) = if images.is_empty() && audios.is_empty() {
        let s = st.settings.read().await.clone();
        crate::ctxpolicy::prepare(&engine, &s, messages, body.get("max_tokens").and_then(Value::as_u64).map(|v| v as u32), crate::openai::parse_enable_thinking(&body).unwrap_or_else(|| engine.thinking_default())).await.map_err(err400)?
    } else {
        (crate::media_order::from_page(messages, raw, &images, &audios), 0) // a69: both kinds in a message: the text keeps the place of each
    };
    // item 18: the page may ask for an answer that obeys a JSON schema (same `response_format` as `/v1`)
    let constraint = crate::jsonschema::for_ui_chat(&body, engine.supports_constraint()).map_err(err400)?;
    let adapters = crate::lora_pick::from_body(&st, &body).await.map_err(err400)?; // a70: the adapter of this conversation
    let req = ChatRequest {
        messages,
        temperature: body.get("temperature").and_then(Value::as_f64).map(|v| v as f32),
        max_tokens: body.get("max_tokens").and_then(Value::as_u64).map(|v| v as u32),
        stop: vec![],
        sampling: crate::engine::SamplingOpts {
            enable_thinking: crate::openai::parse_enable_thinking(&body),
            think_limit: crate::openai::parse_think_limit(&body),
            answer_now: crate::answer_now::register(&body),
            adapters,
            ..Default::default()
        },
        images,
        audios,
        constraint,
    };
    let conv = crate::convstate::ticket(&st, &headers, &body).await; // A28: keep this conversation's state, if asked to
    let stream = crate::convstate::scope(conv, engine.chat(req)).await.map_err(|e| match e.strip_prefix(crate::engine::BAD_REQUEST) {
        Some(m) => err400(m.trim()),
        None => (StatusCode::BAD_GATEWAY, e),
    })?;
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .map(|r| crate::remember::api::mark(crate::ctxpolicy::mark(r, dropped), &facts))
        .map_err(err500)
}

// ------------------------------------------------------- anexos (PDF → texto)

/// Recebe os bytes de um PDF (corpo cru, até 5 MB) e devolve o texto extraído. Nada é gravado em disco.
async fn attach_pdf(body: Body) -> Result<Json<Value>, ApiErr> {
    let bytes = axum::body::to_bytes(body, attach::MAX_FILE_BYTES + 1).await.map_err(|_| err400(attach::too_big()))?;
    // a extração é pesada em CPU: fora do executor assíncrono
    let r = tokio::task::spawn_blocking(move || attach::process_pdf(&bytes))
        .await
        .map_err(|_| err500("Could not read the PDF: internal failure in the extraction"))?;
    r.map(|t| Json(json!(t))).map_err(err400)
}

/// Receives the bytes of a .docx (raw body, up to 5 MB) and returns its text. Nothing is written to disk.
async fn attach_docx(body: Body) -> Result<Json<Value>, ApiErr> {
    let bytes = axum::body::to_bytes(body, attach::MAX_FILE_BYTES + 1).await.map_err(|_| err400(attach::too_big()))?;
    let r = tokio::task::spawn_blocking(move || attach::process_docx(&bytes))
        .await
        .map_err(|_| err500("Could not read the Word document: internal failure"))?;
    r.map(|t| Json(json!(t))).map_err(err400)
}

// ------------------------------------------------ chave da API (/v1)

/// Mostra a chave da API para a tela "API" (protegido pelo token de sessão, como o resto de /api).
/// Is there a newer build of Buriti for this system? Asked by the person in Settings only (`update.rs`); owner only.
async fn update_check(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    crate::update::check(&st.downloads.http()).await.map(Json).map_err(err400)
}

/// Download the version the person confirmed, check it, replace the program file and start again (`update.rs`); owner only.
async fn update_apply(State(st): State<Shared>, Json(body): Json<Value>) -> Result<Json<Value>, ApiErr> {
    crate::update::apply(&st.downloads.http(), body["version"].as_str().unwrap_or("")).await.map(Json).map_err(err400)
}

async fn apikey_get(State(st): State<Shared>) -> Json<Value> {
    Json(json!({ "key": st.api_key.read().await.clone(), "port": st.port }))
}

/// Gera uma chave nova; a antiga deixa de valer na hora (os editores precisam da nova).
async fn apikey_regenerate(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let key = st.paths.new_api_key().map_err(err500)?;
    *st.api_key.write().await = key.clone();
    crate::devlog::add_secret(&key);
    Ok(Json(json!({ "key": key, "port": st.port })))
}

// ------------------------------------------------- histórico (criptografado)

async fn chats_list(State(st): State<Shared>, headers: HeaderMap) -> Json<Value> {
    Json(json!(crate::lan::history_store(&st, &headers).list()))
}

async fn chat_create(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let chat = Chat { id: HistoryStore::new_id(), title: String::new(), created: now(), updated: now(), messages: vec![], model: String::new(), custom_title: false, adapter: String::new() };
    crate::lan::history_store(&st, &headers).save(&chat).map_err(err500)?;
    Ok(Json(json!(chat)))
}

/// Is the model of a conversation still on this computer? (a name in the models folder, or a full path)
fn model_present(models: &std::path::Path, model: &str) -> bool {
    let p = std::path::Path::new(model);
    if p.is_absolute() {
        model.to_ascii_lowercase().ends_with(".gguf") && p.is_file()
    } else {
        (crate::config::valid_model_name(model) && models.join(model).is_file()) || crate::hfmodel::folder::present(models, model)
    }
}

async fn chat_get(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    let chat = crate::lan::history_store(&st, &headers).load(&id).map_err(|e| (StatusCode::NOT_FOUND, e))?;
    let present = !chat.model.is_empty() && model_present(&st.paths.models, &chat.model);
    let mut v = json!(chat);
    v["model_present"] = json!(present);
    Ok(Json(v))
}

#[derive(Deserialize)]
struct ChatBody {
    title: String,
    messages: Vec<Message>,
    #[serde(default)]
    model: String,
    #[serde(default)]
    adapter: String,
}

async fn chat_put(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<ChatBody>) -> Result<Json<Value>, ApiErr> {
    let store = crate::lan::history_store(&st, &headers);
    let prev = store.load(&id).ok();
    let created = prev.as_ref().map(|c| c.created).unwrap_or_else(now);
    // a title the person chose (rename, import) is not replaced by the automatic one
    let custom_title = prev.as_ref().map(|c| c.custom_title).unwrap_or(false);
    let title: String = match &prev {
        Some(c) if custom_title => c.title.clone(),
        _ => b.title.chars().take(80).collect(),
    };
    let mut messages = b.messages;
    for m in &mut messages {
        m.sanitize(); // só metadados de anexo (nome, tamanho, tipo); nunca conteúdo
    }
    let model = b.model.chars().filter(|c| !c.is_control()).take(1000).collect();
    let adapter = b.adapter.chars().filter(|c| !c.is_control()).take(200).collect();
    let chat = Chat { id, title, created, updated: now(), messages, model, custom_title, adapter };
    store.save(&chat).map_err(err400)?;
    Ok(Json(json!({ "ok": true })))
}

async fn chat_delete(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    crate::lan::history_store(&st, &headers).delete(&id).map_err(err400)?;
    crate::convstate::forget_for(&st, &headers, &id);
    Ok(Json(json!({ "ok": true })))
}

#[cfg(test)]
#[path = "cancel_tests.rs"]
mod cancel_tests;

#[cfg(test)]
#[test]
fn a_chat_model_is_looked_for_where_it_was() {
    let dir = std::env::temp_dir().join(format!("buriti-chatmodel-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("here.gguf"), b"x").unwrap();
    std::fs::write(dir.join("note.txt"), b"x").unwrap();
    let full = |n: &str| dir.join(n).display().to_string();
    assert!(model_present(&dir, "here.gguf"));
    assert!(model_present(&dir, &full("here.gguf")));
    for gone in ["gone.gguf", "../here.gguf", "note.txt"] {
        assert!(!model_present(&dir, gone), "{gone}");
    }
    assert!(!model_present(&dir, &full("note.txt")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[path = "translate_tests.rs"]
mod translate_tests;

#[cfg(test)]
#[path = "net_hardening_tests.rs"]
mod net_hardening_tests;

#[cfg(test)]
#[path = "lora_http_tests.rs"]
mod lora_http_tests;
#[cfg(test)]
#[path = "lora_train_http_tests.rs"]
mod lora_train_http_tests;

#[cfg(test)]
#[test]
fn a41_os_text_never_reaches_the_page() {
    // the text of the OS (any language) goes away, the code stays; other messages are untouched
    assert_eq!(without_os_text("Could not create the folder /x/Buriti: Permission denied (os error 13)"), "Could not create the folder /x/Buriti: OS error 13");
    assert_eq!(without_os_text("O sistema n\u{e3}o pode encontrar o arquivo especificado. (os error 2)"), "OS error 2");
    assert_eq!(without_os_text("write failed: disk full (os error 28) while saving"), "write failed: OS error 28 while saving");
    assert_eq!(without_os_text("plain message"), "plain message");
    assert_eq!(without_os_text("odd (os error x) text"), "odd (os error x) text");
    assert_eq!(without_os_text("no close (os error 5"), "no close (os error 5");
    let (code, body) = err500("open failed: Acesso negado. (os error 5)");
    assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(body, "open failed: OS error 5");
    let e = std::io::Error::from_raw_os_error(2);
    let t = io_kind_text(&e);
    assert!(t.starts_with("not found") && t.contains("OS error 2") && t.is_ascii(), "{t}");
    assert_eq!(io_kind_text(&std::io::Error::new(std::io::ErrorKind::Other, "secret C:\\path")), "could not be read");
}
