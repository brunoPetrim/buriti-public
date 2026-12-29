//! API compatível com a OpenAI em `/v1` (só em 127.0.0.1), para usar o modelo carregado como assistente de código ("Buriti Code")
//! em editores (Continue, Cline, JetBrains...): `GET /v1/models`, `POST /v1/chat/completions` e
//! `POST /v1/completions` (com `suffix` = preenchimento no meio, FIM). Autenticação: `Authorization: Bearer
//! <chave>` com a chave estável do usuário (`Paths::api_key_file`), além do `Host` de loopback.
//! `POST /v1/embeddings` e `GET /v1/embeddings/plan` ficam em `embeddings.rs` (D77). Chamada de funções (`tools`) só no chat e só no motor próprio (`tools.rs`, D79); não há múltiplas escolhas (`n` > 1).

use std::{
    collections::HashMap,
    convert::Infallible,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::{stream, Stream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::Notify;

use crate::{
    engine::{self, sse_events, ChatMsg, ChatRequest, CompletionRequest, SamplingOpts},
    server::{active, Shared},
    tools,
};

pub fn router(state: Shared) -> Router<Shared> {
    Router::new()
        .route("/models", get(crate::anthropic::models_handler)) // OpenAI shape, or Anthropic's with `anthropic-version`
        .route("/messages", post(crate::anthropic::messages_handler)) // Anthropic Messages API subset
        .route("/messages/count_tokens", post(crate::anthropic::count_tokens_handler))
        .route("/chat/completions", post(chat_completions))
        .route("/completions", post(completions))
        .route("/responses", post(crate::responses::handler)) // D103
        // D103: audio files are larger than editor prompts (the inner limit wins over the one below)
        .route("/audio/transcriptions", post(crate::transcribe::handler).layer(DefaultBodyLimit::max(crate::transcribe::MAX_BODY)))
        .route("/audio/translations", post(crate::transcribe::translations_handler).layer(DefaultBodyLimit::max(crate::transcribe::MAX_BODY)))
        .route("/embeddings", post(crate::embeddings::handler)) // D77
        .route("/embeddings/plan", get(crate::embeddings::plan_handler))
        .route("/rerank", post(crate::rerank::handler)) // D152
        .route("/systemone", post(crate::clef_api::handler)) // typed decisions of a Clef decision model (own engine only)
        .route("/fim/plan", get(crate::fim::plan_handler)) // D78
        .route("/images/generations", post(crate::imagegen::api::v1_generate)) // image generation in the own engine
        .route("/audio/speech", post(crate::audiogen_api::v1_speech)) // text to speech in the own engine (owner-only, wav or pcm)
        .merge(crate::v1_files::routes()) // files sent once and cited by id (a70)
        .merge(crate::videogen::api::v1::routes()) // video generation in the own engine (OpenAI-shaped, asynchronous)
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024)) // prompts de editor com muito código
        .layer(middleware::from_fn_with_state(state, guard))
}

/// Comparação em tempo constante (não vaza, pelo tempo, quantos caracteres da chave estão certos).
fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub(crate) fn oai_err(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": { "message": msg.into(), "type": kind, "param": null, "code": null } }))).into_response()
}

/// Host de loopback (contra DNS rebinding) e chave da API (contra outros sites e programas locais).
pub(crate) async fn guard(State(st): State<Shared>, req: Request, next: Next) -> Response {
    // test-only planted defect (imagegen tests): the image route without the key
    if cfg!(test) && crate::imagegen::plant(2) && req.uri().path().ends_with("/images/generations") {
        return next.run(req).await;
    }
    // the Anthropic routes (and clients that send `anthropic-version`) get their error shape
    let anth = crate::anthropic::wants_anthropic_errors(req.headers(), req.uri().path());
    let deny = |msg: &str| if anth { crate::anthropic::err(StatusCode::UNAUTHORIZED, "authentication_error", msg) } else { oai_err(StatusCode::UNAUTHORIZED, "invalid_request_error", msg) };
    let host_ok = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .map(|h| {
            let h = h.to_ascii_lowercase();
            h == format!("127.0.0.1:{}", st.port) || h == format!("localhost:{}", st.port)
        })
        .unwrap_or(false);
    if !host_ok {
        return deny("Invalid Host: use http://127.0.0.1:<port>/v1");
    }
    let given = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
        .or_else(|| req.headers().get("x-api-key").and_then(|h| h.to_str().ok()))
        .map(str::trim)
        .unwrap_or("");
    let key = st.api_key.read().await.clone();
    if given.is_empty() || !ct_eq(given, &key) {
        return deny("API key missing or incorrect. Copy the key from the \"API\" screen of Buriti and send `Authorization: Bearer <key>` (or `x-api-key: <key>`).");
    }
    // developer panel: one line per request (method, path, status, time; never a body or a query)
    let (method, path, t0) = (req.method().to_string(), req.uri().path().to_string(), std::time::Instant::now());
    let r = next.run(req).await;
    if path != "/metrics" {
        // a monitoring program asks every few seconds: its lines would push the others out of the log
        crate::devpanel::log_request(&method, &path, r.status().as_u16(), t0.elapsed().as_millis());
    }
    r
}

pub(crate) fn model_id(s: &crate::config::Settings) -> String {
    if !s.model_path.is_empty() {
        std::path::Path::new(&s.model_path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
    } else {
        s.model.clone()
    }
}

pub(crate) async fn models(State(st): State<Shared>) -> Json<Value> {
    let id = model_id(&*st.settings.read().await);
    let mut data: Vec<Value> = if id.is_empty() { vec![] } else { vec![json!({ "id": id, "object": "model", "created": 0, "owned_by": "buriti" })] };
    // extensão do Buriti (D79): se o modelo carregado aceita `tools`, em que formato e com que ressalvas (ou o que usar no lugar)
    if let Some(m) = data.first_mut() {
        let e = active(&st).await;
        if matches!(e.status().await.state, "ready" | "sleeping") {
            m["buriti_tools"] = e.tool_support().describe();
        }
        // a70: the LoRA adapters that a request can name (`lora` or `adapter`)
        let adapters = crate::lora_pick::listed(&st).await;
        if adapters.as_array().is_some_and(|a| !a.is_empty()) {
            m["buriti_adapters"] = adapters;
        }
    }
    // D146: the other installed models, which a request can name (the engine loads one on demand)
    let loaded = data.first().and_then(|m| m["id"].as_str()).map(str::to_string);
    let extras: Vec<String> = crate::resident::loaded(&st).await.into_iter().map(|x| x.model).collect();
    for id in crate::v1_swap::installed_ids(&st.paths) {
        if loaded.as_deref() != Some(id.as_str()) {
            let resident = extras.contains(&id);
            data.push(json!({ "id": id, "object": "model", "created": 0, "owned_by": "buriti", "buriti_loaded": resident }));
        }
    }
    // named custom models (`named_models.rs`): a name that stands for a base model with a saved prompt and parameters
    for (name, base) in crate::named_models::listed(&st.paths) {
        data.push(json!({ "id": name, "object": "model", "created": 0, "owned_by": "buriti", "buriti_loaded": false, "buriti_base": base }));
    }
    Json(json!({ "object": "list", "data": data }))
}

// ---------------------------------------------------------------- entrada

fn parse_stop(v: &Value) -> Vec<String> {
    match v.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).take(8).collect(),
        _ => vec![],
    }
}

fn parse_max_tokens(v: &Value) -> Option<u32> {
    v.get("max_tokens").or_else(|| v.get("max_completion_tokens")).and_then(Value::as_u64).map(|n| n.min(u32::MAX as u64) as u32)
}

/// The thinking switch (D173, D198): `chat_template_kwargs.enable_thinking` (what llama-server and the editors send) wins over a
/// top-level `enable_thinking`, then come the spellings of other APIs: `thinking` (`{"type":"disabled"|"enabled"}` as Anthropic,
/// DeepSeek and GLM send it, or a plain boolean), `reasoning_effort` (OpenAI: `"none"` = off, `minimal`/`low`/`medium`/`high`/
/// `xhigh` = on) and `reasoning` (OpenRouter: `{"effort": ...}` or `{"enabled": bool}`). Anything unrecognised counts as absent.
pub(crate) fn parse_enable_thinking(v: &Value) -> Option<bool> {
    let effort = |e: Option<&str>| match e.map(str::to_ascii_lowercase).as_deref() {
        Some("none") | Some("off") | Some("disabled") => Some(false),
        Some("minimal") | Some("low") | Some("medium") | Some("high") | Some("xhigh") => Some(true),
        _ => None,
    };
    v.get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| v.get("enable_thinking").and_then(Value::as_bool))
        .or_else(|| match v.get("thinking") {
            Some(Value::Bool(b)) => Some(*b),
            Some(t) => match t.get("type").and_then(Value::as_str) {
                Some("disabled") => Some(false),
                Some("enabled") | Some("adaptive") => Some(true),
                _ => None,
            },
            None => None,
        })
        .or_else(|| effort(v.get("reasoning_effort").and_then(Value::as_str)))
        .or_else(|| {
            let r = v.get("reasoning")?;
            r.get("enabled").and_then(Value::as_bool).or_else(|| effort(r.get("effort").and_then(Value::as_str)))
        })
}

/// `temperature`: a number from 0 to 2, as OpenAI documents it. Outside that range, or with another type, the request is refused
/// (the other APIs of Buriti already did; this one took -5 without a word). Absent or null = the model's own value.
pub(crate) fn parse_temperature(v: &Value) -> Result<Option<f32>, String> {
    #[cfg(test)]
    if std::env::var("BURITI_PLANT_A69_TEMP").ok().as_deref() == Some("1") {
        return Ok(v.get("temperature").and_then(Value::as_f64).map(|x| x as f32)); // planted defect: no range check
    }
    match v.get("temperature") {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x.as_f64().filter(|x| (0.0..=2.0).contains(x)).map(|x| Some(x as f32)).ok_or_else(|| "`temperature` must be a number from 0 to 2.".to_string()),
    }
}

/// Parâmetros de amostragem do corpo do pedido. Valores fora da faixa são limitados à faixa válida (não viram erro:
/// os editores mandam valores estranhos de vez em quando). `null` equivale a ausente.
pub(crate) fn parse_sampling(v: &Value) -> SamplingOpts {
    let f = |k: &str| v.get(k).and_then(Value::as_f64).filter(|x| x.is_finite()).map(|x| x as f32);
    SamplingOpts {
        top_p: f("top_p").map(|x| x.clamp(0.0, 1.0)),
        top_k: v.get("top_k").and_then(Value::as_i64).map(|x| x.clamp(0, 100_000) as u32),
        min_p: f("min_p").map(|x| x.clamp(0.0, 1.0)),
        repeat_penalty: f("repeat_penalty").filter(|x| *x > 0.0).map(|x| x.min(4.0)),
        frequency_penalty: f("frequency_penalty").map(|x| x.clamp(-2.0, 2.0)),
        presence_penalty: f("presence_penalty").map(|x| x.clamp(-2.0, 2.0)),
        seed: v.get("seed").and_then(|s| s.as_u64().or_else(|| s.as_i64().map(|i| i as u64))),
        logprobs: None, // validated by each handler (the two endpoints read it differently): `crate::logprobs`
        enable_thinking: parse_enable_thinking(v),
        truncate_history_thinking: parse_truncate_history_thinking(v),
        reasoning_effort: crate::reasoning_effort::parse_request(v).ok().flatten(), // A21 (an invalid value is refused by the chat handler)
        think_limit: parse_think_limit(v),
        answer_now: None, // the button of the page only
        adapters: None,   // read by each handler (it needs the settings): `crate::lora_pick`
    }
}

/// A64-THINK: `thinking_limit`, the most tokens of thinking before the answer (an extension of Buriti). Zero, a negative number or another type = no limit.
pub(crate) fn parse_think_limit(v: &Value) -> Option<u32> {
    v.get("thinking_limit").and_then(Value::as_i64).filter(|n| *n > 0).map(|n| n.min(1_000_000) as u32)
}

/// A19: `chat_template_kwargs.truncate_history_thinking` (a JSON boolean), the Granite 4.2 template variable; llama-server takes it the same way.
/// A non-boolean value, a missing key or any other template variable counts as absent (llama.cpp also ignores variables the template does not use).
pub(crate) fn parse_truncate_history_thinking(v: &Value) -> Option<bool> {
    let raw = v.get("chat_template_kwargs").and_then(|k| k.get("truncate_history_thinking"));
    #[cfg(test)]
    if std::env::var("BURITI_PLANT_A19_GRANITE").ok().as_deref() == Some("4") && raw.is_some_and(Value::is_string) {
        return Some(true); // planted defect: a string counts as true
    }
    raw.and_then(Value::as_bool)
}

/// The engine's events, with the `logprobs` alternatives cut to the number requested (D91).
fn engine_events(upstream: engine::ByteStream, logprobs: Option<usize>) -> impl Stream<Item = Value> + Send {
    sse_events(upstream).map(move |v| match logprobs {
        Some(n) => crate::logprobs::trim_event(v, n),
        None => v,
    })
}

/// Orçamento de tokens do prompt de um completar. `max_prompt_tokens` (extensão do Buriti, opcional) vale para qualquer
/// completar e é limitado a `MIN_PROMPT_TOKENS..=MAX_PROMPT_TOKENS`; sem ele, um pedido com `suffix` (FIM) usa
/// `FIM_DEFAULT_PROMPT_TOKENS` e um sem `suffix` só tem o limite do contexto (`None`). Valor que não é inteiro não
/// negativo vale como ausente.
fn resolve_prompt_budget(v: &Value, has_suffix: bool) -> Option<usize> {
    match v.get("max_prompt_tokens").and_then(Value::as_u64) {
        Some(n) => Some((n.min(engine::MAX_PROMPT_TOKENS as u64) as usize).max(engine::MIN_PROMPT_TOKENS)),
        None => has_suffix.then_some(engine::FIM_DEFAULT_PROMPT_TOKENS),
    }
}

// ------------------------------------------------ "o último vence" (só FIM)

/// Regra "o último pedido vence" para `/v1/completions` COM `suffix` (nunca no chat). Motivo: o editor dispara um pedido
/// de autocompletar por tecla e cancela fechando a conexão, mas alguns demoram ou nem fecham, e o motor pode atender um só
/// pedido por vez (configuração `parallel`, D92): sem isso, os pedidos velhos (já obsoletos) fazem fila na frente do atual e o prefill de cada um gasta dezenas
/// de segundos de CPU. RISCO: dois programas diferentes pedindo FIM ao mesmo tempo com o mesmo `User-Agent` (por
/// exemplo dois editores baseados no mesmo cliente HTTP) cancelariam um ao outro; o pedido cancelado recebe uma resposta
/// vazia e válida (texto vazio, `finish_reason: "stop"`), não um erro. Só vale para pedidos que ainda esperam ou ainda
/// não produziram nenhum texto: quem já começou a responder termina (ou é cancelado pelo cliente). Para desligar:
/// `BURITI_FIM_LATEST_WINS=0` ou `FIM_LATEST_WINS = false`.
pub const FIM_LATEST_WINS: bool = true;

fn latest_wins_enabled() -> bool {
    FIM_LATEST_WINS && std::env::var("BURITI_FIM_LATEST_WINS").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Um completar FIM em andamento (esperando a vez, no prefill ou gerando).
struct Inflight {
    id: u64,
    /// acorda o pedido para ele encerrar (substituído por outro mais novo)
    cancel: Notify,
    /// já saiu texto para o cliente: não pode mais ser substituído
    produced: AtomicBool,
    superseded: AtomicBool,
}

/// Pedidos FIM em andamento por cliente (a chave é o `User-Agent`; sem ele, todos caem na chave vazia).
#[derive(Default)]
struct FimRegistry {
    map: Mutex<HashMap<String, Vec<Arc<Inflight>>>>,
    next_id: AtomicU64,
}

impl FimRegistry {
    /// Registra um pedido novo do cliente `key` e substitui os mais velhos do mesmo cliente que ainda não produziram texto.
    fn enter(&'static self, key: &str) -> FimTicket {
        let inflight = Arc::new(Inflight { id: self.next_id.fetch_add(1, Ordering::Relaxed), cancel: Notify::new(), produced: AtomicBool::new(false), superseded: AtomicBool::new(false) });
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let list = map.entry(key.to_string()).or_default();
        for old in list.iter() {
            if !old.produced.load(Ordering::SeqCst) && !old.superseded.swap(true, Ordering::SeqCst) {
                old.cancel.notify_one();
            }
        }
        list.push(inflight.clone());
        FimTicket { inflight, reg: self, key: key.to_string() }
    }

    fn leave(&self, key: &str, id: u64) {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(list) = map.get_mut(key) {
            list.retain(|i| i.id != id);
            if list.is_empty() {
                map.remove(key);
            }
        }
    }
}

fn fim_registry() -> &'static FimRegistry {
    static R: OnceLock<FimRegistry> = OnceLock::new();
    R.get_or_init(FimRegistry::default)
}

/// Fica vivo enquanto o pedido FIM durar (preso ao fluxo ou ao handler); ao cair, sai do registro.
struct FimTicket {
    inflight: Arc<Inflight>,
    reg: &'static FimRegistry,
    key: String,
}

impl Drop for FimTicket {
    fn drop(&mut self) {
        self.reg.leave(&self.key, self.inflight.id);
    }
}

type EventStream = Pin<Box<dyn Stream<Item = Value> + Send>>;

/// Envolve o fluxo de eventos do motor: marca o pedido como "já produziu" no 1º texto e o encerra se for substituído.
/// Sem `ticket` (chat, ou completar sem `suffix`) devolve o fluxo como veio. Ao encerrar, o fluxo do motor é derrubado:
/// o receptor do canal cai e o motor próprio abandona o pedido (na fila, antes do prefill; no prefill, entre os lotes).
fn track(events: impl Stream<Item = Value> + Send + 'static, ticket: Option<FimTicket>) -> EventStream {
    let Some(ticket) = ticket else { return Box::pin(events) };
    let inflight = ticket.inflight.clone();
    let waiting = inflight.clone();
    let stop = async move { waiting.cancel.notified().await };
    Box::pin(events.take_until(stop).inspect(move |v| {
        let _keep_registered = &ticket;
        if !chunk_parts(v, false).0.is_empty() {
            inflight.produced.store(true, Ordering::SeqCst);
        }
    }))
}

/// Resposta de um pedido substituído antes de começar: completar vazio e válido (não é erro para o editor).
fn superseded_reply(stream: bool, mk: &dyn Fn(Vec<Value>, Option<Value>) -> Value) -> Response {
    let choice = json!({ "index": 0, "text": "", "logprobs": null, "finish_reason": "stop" });
    if stream {
        sse_response(stream::iter(vec![sse_line(&mk(vec![choice], None)), Bytes::from_static(b"data: [DONE]\n\n")]))
    } else {
        Json(mk(vec![choice], None)).into_response()
    }
}

/// Recusa o que a API não implementa em vez de ignorar em silêncio (o editor mostraria um resultado errado).
/// `tools` só existe no chat (D79); `functions` (o formato antigo) e `tools` em `/v1/completions` continuam recusados.
fn unsupported(v: &Value, chat: bool) -> Option<&'static str> {
    if v.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
        return Some("`n` other than 1 is not supported.");
    }
    let nonempty = |k: &str| v.get(k).is_some_and(|x| !x.is_null() && x.as_array().map(|a| !a.is_empty()).unwrap_or(true));
    if nonempty("functions") {
        return Some("`functions` (the old OpenAI format) is not supported; send `tools`.");
    }
    if !chat && nonempty("tools") {
        return Some("Function calling (`tools`) only exists in /v1/chat/completions.");
    }
    None
}

/// `content` pode ser texto ou uma lista de partes (`[{"type":"text","text":"..."}]`).
pub(crate) fn content_text(c: &Value) -> Result<String, String> {
    match c {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") | None => out.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                    Some(other) => return Err(format!("content of type `{other}` is not supported (text only).")),
                }
            }
            Ok(out)
        }
        _ => Err("Invalid `content`.".into()),
    }
}

fn parse_messages(v: &Value) -> Result<Vec<ChatMsg>, String> {
    let arr = v.get("messages").and_then(Value::as_array).ok_or("`messages` is missing.")?;
    let mut out = Vec::new();
    for m in arr {
        let role = match m.get("role").and_then(Value::as_str).unwrap_or("") {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" => "assistant",
            other => return Err(format!("role `{other}` is not supported (use system, user or assistant).")),
        };
        out.push(ChatMsg { role: role.to_string(), content: content_text(m.get("content").unwrap_or(&Value::Null))? });
    }
    if out.is_empty() {
        return Err("`messages` vazio.".into());
    }
    Ok(out)
}

// ----------------------------------------------------------------- saída

pub(crate) fn rand_id(prefix: &str) -> String {
    let mut b = [0u8; 12];
    let _ = getrandom::fill(&mut b);
    format!("{prefix}-{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>())
}

/// Id de chamada de função no estilo da OpenAI (`call_<hex>`).
pub(crate) fn call_id() -> String {
    rand_id("call").replacen('-', "_", 1)
}

pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn sse_line(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

pub(crate) async fn ready_engine(st: &Shared) -> Result<std::sync::Arc<dyn engine::Engine>, Response> {
    ready(active(st).await).await
}

async fn ready(e: std::sync::Arc<dyn engine::Engine>) -> Result<std::sync::Arc<dyn engine::Engine>, Response> {
    e.wake().await.map_err(engine_failure)?;
    if e.status().await.state != "ready" {
        return Err(oai_err(StatusCode::CONFLICT, "model_not_ready", "No model is loaded and ready. Open Buriti, choose the model and start the engine."));
    }
    Ok(e)
}

/// Like `ready_engine`, for a request that may name the model to run on (D146): swaps to an installed model it names and returns
/// the lease that keeps that model loaded until the response ends. With no `model`, or the loaded one, nothing else changes.
pub(crate) async fn ready_engine_for(st: &Shared, model: Option<&str>) -> Result<(std::sync::Arc<dyn engine::Engine>, crate::v1_swap::Lease), Response> {
    let lease = crate::v1_swap::acquire(st, model).await?;
    let engine = match lease.engine() {
        Some(e) if !crate::resident::plant(9) => ready(e).await?,
        _ => ready_engine(st).await?,
    };
    Ok((engine, lease))
}

pub(crate) fn engine_failure(e: String) -> Response {
    if let Some(msg) = e.strip_prefix(engine::BAD_REQUEST) {
        oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", crate::errcode::english(msg.trim()))
    } else {
        oai_err(StatusCode::BAD_GATEWAY, "engine_error", e)
    }
}

pub(crate) fn sse_response(body: impl futures_util::Stream<Item = Bytes> + Send + 'static) -> Response {
    let body = body.map(Ok::<_, Infallible>);
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Texto e motivo de parada de um bloco do motor (`delta.content` no chat, `text` no completion).
fn chunk_parts(v: &Value, chat: bool) -> (String, Option<String>) {
    let ch = &v["choices"][0];
    let text = if chat { ch["delta"]["content"].as_str() } else { ch["text"].as_str() };
    (text.unwrap_or("").to_string(), ch["finish_reason"].as_str().map(str::to_string))
}

/// The thinking text of a chat chunk (`delta.reasoning_content`, which llama.cpp sends for models that think aloud, such as
/// gpt-oss). Empty when the engine sends none (the own engine never does); only a string counts.
fn chunk_reasoning(v: &Value) -> String {
    v["choices"][0]["delta"]["reasoning_content"].as_str().unwrap_or("").to_string()
}

/// Contagem de tokens de um bloco do motor (`usage`), normalizada para os três campos da OpenAI. Aceita só números;
/// o `total_tokens` que faltar é a soma dos outros dois. Qualquer outra coisa (por exemplo os `timings` do llama.cpp) é descartada.
pub(crate) fn normalize_usage(v: &Value) -> Option<Value> {
    let u = v.get("usage").filter(|u| u.is_object())?;
    let p = u.get("prompt_tokens").and_then(Value::as_u64)?;
    let c = u.get("completion_tokens").and_then(Value::as_u64)?;
    let t = u.get("total_tokens").and_then(Value::as_u64).unwrap_or(p + c);
    let mut out = json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": t });
    // A44: prompt tokens served from the cache. The own engine sends `usage.prompt_tokens_details.cached_tokens` (the tokens of the KV
    // cache, saved conversation or disk prefix it did not recompute); llama-server sends `timings.cache_n` next to the usage. When
    // neither is there the field is left out (never invented). Never larger than `prompt_tokens`.
    let cached = u.get("prompt_tokens_details").and_then(|d| d.get("cached_tokens")).and_then(Value::as_u64).or_else(|| v.get("timings").and_then(|t| t.get("cache_n")).and_then(Value::as_u64));
    if let Some(n) = cached {
        let n = if reuse_plant(1) {
            0 // planted: the count is lost
        } else if reuse_plant(2) {
            p // planted: everything counts as cached
        } else {
            n.min(p)
        };
        out["prompt_tokens_details"] = json!({ "cached_tokens": n });
    }
    Some(out)
}

/// Test plants of A44 (`BURITI_PLANT_A44_REUSE=<n>`, read once per process, only under `cfg(test)`).
pub(crate) fn reuse_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        return *V.get_or_init(|| std::env::var("BURITI_PLANT_A44_REUSE").ok().and_then(|v| v.parse().ok())) == Some(n);
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

/// `stream_options.include_usage` do pedido: só com `true` explícito o fluxo ganha o bloco final de `usage`.
fn wants_stream_usage(body: &Value) -> bool {
    body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false)
}

/// Blocos de saída (já no formato da OpenAI) para um evento do motor. `mk(choices, usage)` monta o bloco completo
/// (id, modelo...). O texto/parada sai como antes; com `include_usage`, a contagem do motor vira um bloco à parte, com
/// `choices: []` (como a OpenAI), logo depois do bloco do `finish_reason`. Sem `include_usage` o `usage` nunca sai.
fn stream_chunks(v: &Value, chat: bool, include_usage: bool, mk: &dyn Fn(Vec<Value>, Option<Value>) -> Value) -> Vec<Value> {
    let (text, finish) = chunk_parts(v, chat);
    let logprobs = &v["choices"][0]["logprobs"]; // D91: null unless requested
    let reasoning = if chat { chunk_reasoning(v) } else { String::new() };
    let mut out = Vec::new();
    if !(text.is_empty() && finish.is_none() && logprobs.is_null() && reasoning.is_empty()) {
        let choice = if chat {
            let mut delta = if text.is_empty() { json!({}) } else { json!({ "content": text }) };
            if !reasoning.is_empty() {
                delta["reasoning_content"] = json!(reasoning);
            }
            let mut c = json!({ "index": 0, "delta": delta, "finish_reason": finish });
            if !logprobs.is_null() {
                c["logprobs"] = logprobs.clone();
            }
            c
        } else {
            json!({ "index": 0, "text": text, "logprobs": logprobs, "finish_reason": finish })
        };
        out.push(mk(vec![choice], None));
    }
    if include_usage {
        if let Some(mut u) = normalize_usage(v) {
            if reuse_plant(3) {
                u.as_object_mut().map(|o| o.remove("prompt_tokens_details")); // planted: the final chunk of the stream loses the field
            }
            out.push(mk(vec![], Some(u)));
        }
    }
    out
}

/// Corpo JSON do pedido. Lê os bytes (sem exigir `Content-Type: application/json`, que alguns clientes omitem) e responde
/// erro de JSON no formato da OpenAI (o extrator padrão do axum responderia texto puro, que os editores mostram como "erro desconhecido").
fn parse_body(raw: &[u8]) -> Result<Value, Response> {
    match serde_json::from_slice::<Value>(raw) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", "The body must be a JSON object.")),
        Err(e) => Err(oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("Invalid JSON: {e}"))),
    }
}

// -------------------------------------------------------------- endpoints

/// A chat request accepted and running in the engine: its events and what is needed to shape the answer.
pub(crate) struct ChatRun {
    pub upstream: engine::ByteStream,
    /// the extra resident model that answers (`None` = the model of the settings)
    pub served: Option<String>,
    /// set when the answer must be read back as function calls
    pub tool: Option<(tools::ToolFormat, Vec<String>, tools::ToolChoice)>,
    pub logprobs: Option<usize>,
    /// messages left out because the conversation did not fit the context (D234; the header `x-buriti-context-dropped`)
    pub dropped: usize,
}

fn bad_request(msg: impl Into<String>) -> Response {
    oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

/// Takes the `input_audio` parts out of `messages` (the OpenAI shape, base64 WAV only); `usize` is the message index.
fn take_audios(body: &mut Value) -> Result<Vec<(usize, Vec<u8>)>, String> {
    let mut out = Vec::new();
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else { return Ok(out) };
    for (mi, m) in messages.iter_mut().enumerate() {
        let user = m.get("role").and_then(Value::as_str) == Some("user");
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else { continue };
        let is_audio = |p: &Value| p.get("type").and_then(Value::as_str) == Some("input_audio");
        for p in parts.iter().filter(|p| is_audio(p)) {
            if !user {
                return Err("Audio is only accepted in user messages.".into());
            }
            if out.len() >= crate::audio::MAX_AUDIOS_PER_REQUEST {
                return Err("Only one audio per request is supported; remove the earlier audio from the history.".into());
            }
            let a = p.get("input_audio").and_then(Value::as_object).ok_or("An `input_audio` part needs the object `input_audio` with `data` and `format`.")?;
            if a.get("format").and_then(Value::as_str) != Some("wav") {
                return Err("`input_audio.format` must be `wav`.".into());
            }
            let data = a.get("data").and_then(Value::as_str).ok_or("`input_audio.data` is missing.")?;
            if data.len() > crate::transcribe::MAX_BODY.div_ceil(3) * 4 || data.is_empty() || data.len() % 4 != 0 {
                return Err("`input_audio.data` is not valid base64 or is too large.".into());
            }
            let pad = data.bytes().rev().take(2).take_while(|&c| c == b'=').count();
            let wav = crate::image::b64_decode_exact(data, data.len() / 4 * 3 - pad).map_err(|_| "`input_audio.data` is not valid base64.".to_string())?;
            out.push((mi, wav));
        }
        parts.retain(|p| !is_audio(p));
    }
    Ok(out)
}

/// Checks a `/v1/chat/completions` body and starts it. `raw` is the body as text (the key order of `tools` matters).
/// `/v1/responses` (D103) builds an equivalent body and goes through here too.
pub(crate) async fn start_chat(st: &Shared, mut body: Value, raw: &[u8]) -> Result<ChatRun, Response> {
    // a named custom model becomes its base model with the stored prompt and parameters merged in (`named_models.rs`)
    crate::named_models::resolve_body(st, &mut body).await?;
    if let Some(m) = unsupported(&body, true) {
        return Err(bad_request(m));
    }
    let logprobs = crate::logprobs::parse_chat(&body).map_err(bad_request)?;
    // com ferramentas (D79) as mensagens são montadas por `tools::plan` (precisa do motor, que diz o formato do modelo)
    let uses_tools = tools::wants_tools(&body);
    // D103: a forced call without anything to call used to be ignored
    let forces = body.get("tool_choice").is_some_and(|c| c.is_object() || c == "required");
    if forces && !uses_tools {
        return Err(bad_request("`tool_choice` forces a function call, but there are no `tools`."));
    }
    // a69: the text of the messages keeps the place of each picture and clip; `mixed` = both kinds (with `tools`: `place_images`, and audio is refused below)
    let mixed = !uses_tools && crate::media_order::mark_v1(&mut body);
    // D103: `image_url` parts leave the messages here; they are decoded once the engine says what it takes
    // A21-S26: with `tools` the images stay in the text as sentinels until the template has rendered the messages (`place_images`)
    let mut images = crate::v1_images::take_images_tagged(&mut body, uses_tools).map_err(bad_request)?;
    let audios = take_audios(&mut body).map_err(bad_request)?;
    if !audios.is_empty() && uses_tools {
        return Err(bad_request(crate::media_order::REFUSED));
    }
    let plain = if uses_tools { None } else { Some(parse_messages(&body).map_err(bad_request)?) };
    // saída restrita (D82): `response_format` com `json_object` ou `json_schema`
    let mut constraint = crate::jsonschema::from_response_format(&body).map_err(bad_request)?;
    if constraint.is_some() && uses_tools {
        return Err(bad_request("`response_format` cannot be combined with `tools` in this version."));
    }
    let keep = crate::idle::parse_keep_alive(&body).map_err(bad_request)?;
    let adapters = crate::lora_pick::from_body(st, &body).await.map_err(|e| bad_request(crate::errcode::english(&e)))?; // a70
    let (engine, lease) = ready_engine_for(st, body.get("model").and_then(Value::as_str)).await?;
    engine.set_keep_alive(keep);
    if mixed && (engine.vision().is_none() || engine.audio().is_none()) {
        return Err(bad_request(crate::media_order::REFUSED)); // only a model that sees AND hears takes both
    }
    // D129: typed translation content becomes the template's instruction, only for a model whose template takes it
    let mut plain = plain;
    if plain.is_some() && engine.typed_translation() && crate::translate_typed::rewrite(&mut body).map_err(|e| bad_request(crate::errcode::english(&e)))? {
        plain = Some(parse_messages(&body).map_err(bad_request)?);
    }
    if constraint.is_some() && !engine.supports_constraint() {
        return Err(bad_request("`response_format` is only available with Buriti's own engine (Settings, Engine); the llama.cpp engine does not apply it here."));
    }
    let (mut messages, tool) = match plain {
        Some(m) => (m, None),
        None => {
            let p = tools::plan(&body, raw, &engine.tool_support()).map_err(bad_request)?;
            // D103: a forced call is enforced with a grammar
            if matches!(p.choice, tools::ToolChoice::Required | tools::ToolChoice::Named(_)) {
                if !engine.supports_constraint() {
                    return Err(bad_request("`tool_choice` \"required\" or a named function can only be enforced by Buriti's own engine; use \"auto\"."));
                }
                constraint = crate::forced::grammar(&body, &p.fmt, &p.offered, &p.choice).map_err(bad_request)?;
            }
            let parses = p.parses();
            (p.messages, parses.then_some((p.fmt, p.offered, p.choice)))
        }
    };
    // D91: a call is buffered and rewritten into `tool_calls`, so its tokens have no place in `logprobs.content`; refused rather
    // than answered with entries that do not match the content (`tool_choice: "none"` parses nothing and is accepted)
    if logprobs.is_some() && tool.is_some() {
        return Err(bad_request("`logprobs` cannot be combined with `tools` in this version."));
    }
    if uses_tools && !images.is_empty() {
        crate::v1_images::place_images(&mut messages, &mut images).map_err(bad_request)?;
    }
    let images = if images.is_empty() {
        vec![]
    } else {
        let Some(caps) = engine.vision() else {
            return Err(bad_request("The active model or engine does not accept images. Use Buriti's own engine on the CPU with a vision model."));
        };
        let decoded = tokio::task::spawn_blocking(move || images.iter().map(|i| crate::v1_images::to_chat_image(i, caps)).collect::<Result<Vec<_>, _>>()).await;
        let decoded = match decoded {
            Ok(r) => r.map_err(bad_request)?,
            Err(_) => return Err(oai_err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "Could not process the image.")),
        };
        let tokens = decoded.iter().map(|i| i.n_tiles() * caps.per_tile + 8).sum();
        crate::attach::check_context(&messages, st.settings.read().await.ctx_size, tokens).map_err(|e| bad_request(crate::errcode::english(&e)))?;
        decoded
    };
    let audios = if audios.is_empty() {
        vec![]
    } else {
        let Some(caps) = engine.audio() else {
            return Err(bad_request("The active model or engine does not accept audio. Load an audio model (Voxtral Mini) with its audio projector."));
        };
        let decoded = tokio::task::spawn_blocking(move || {
            audios
                .into_iter()
                .map(|(msg, file)| {
                    let s = crate::wavconv::to_16k_mono(&file)?;
                    let samples = s.iter().map(|&v| v as f32 / 32768.0).collect();
                    Ok(crate::audio::ChatAudio { msg, wav: crate::transcribe::wav_of(&s), samples })
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .await;
        let decoded = match decoded {
            Ok(r) => r.map_err(bad_request)?,
            Err(_) => return Err(oai_err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "Could not process the audio.")),
        };
        let tokens = decoded.iter().map(|a| caps.tokens(a.samples.len())).sum();
        crate::attach::check_context(&messages, st.settings.read().await.ctx_size, tokens).map_err(|e| bad_request(crate::errcode::english(&e)))?;
        decoded
    };
    let temperature = parse_temperature(&body).map_err(bad_request)?;
    crate::reasoning_effort::parse_request(&body).map_err(bad_request)?; // A21: an invalid `reasoning_effort` is a 400, not a silent default
    // D234: what happens when the conversation does not fit (images and audio keep their size check above)
    let (messages, dropped) = if images.is_empty() && audios.is_empty() {
        let s = st.settings.read().await.clone();
        crate::ctxpolicy::prepare(&engine, &s, messages, parse_max_tokens(&body), parse_enable_thinking(&body).unwrap_or(true)).await.map_err(|e| bad_request(crate::errcode::english(&e)))?
    } else {
        (messages, 0)
    };
    let req = ChatRequest {
        messages,
        temperature,
        max_tokens: parse_max_tokens(&body),
        stop: parse_stop(&body),
        sampling: SamplingOpts { logprobs, adapters, ..parse_sampling(&body) },
        images,
        audios,
        constraint,
    };
    let served = lease.served();
    let upstream = lease.hold(engine.chat(req).await.map_err(engine_failure)?);
    Ok(ChatRun { upstream, served, tool, logprobs, dropped })
}

async fn chat_completions(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let mut body = match parse_body(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad_request(e);
    }
    if let Err(e) = crate::v1_files::resolve(&st, &headers, &mut body, crate::v1_files::Door::Chat).await {
        return e.answer(false);
    }
    let stream_out = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = wants_stream_usage(&body);
    let ChatRun { upstream, served, tool, logprobs, dropped } = match start_chat(&st, body, &raw).await {
        Ok(r) => r,
        Err(r) => return r,
    };
    let (id, created, model) = (rand_id("chatcmpl"), unix_now(), match served { Some(m) => m, None => model_id(&*st.settings.read().await) });
    let (id_c, model_c) = (id.clone(), model.clone());
    let mk = move |choices: Vec<Value>, usage: Option<Value>| {
        let mut c = json!({ "id": id_c, "object": "chat.completion.chunk", "created": created, "model": model_c, "choices": choices });
        if let Some(u) = usage {
            c["usage"] = u;
        }
        c
    };

    if stream_out {
        let first = sse_line(&mk(vec![json!({ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": null })], None));
        let done = stream::once(async { Bytes::from_static(b"data: [DONE]\n\n") });
        if let Some((fmt, offered, choice)) = tool {
            // com ferramentas: o texto sai ao vivo até o início de uma chamada; a chamada sai inteira, num bloco, no fim
            let mut ts = tools::ToolStream::new(&fmt, &offered);
            // A19 (G1): the JSON call formats go out in fragments as the model writes them (the others keep the whole call)
            ts.stream_fragments(call_id);
            // A27: a ping now and then while a call is held (`tools/pings.rs`)
            let mut quiet = tools::pings::Quiet::new();
            let events = sse_events(upstream).flat_map(move |v| stream::iter(tool_event_pinged(&v, &mut ts, &choice, include_usage, &mk, &mut quiet, std::time::Instant::now())));
            return crate::ctxpolicy::mark(sse_response(stream::once(async move { first }).chain(events).chain(done)), dropped);
        }
        let events = engine_events(upstream, logprobs).flat_map(move |v| stream::iter(stream_chunks(&v, true, include_usage, &mk).iter().map(sse_line).collect::<Vec<_>>()));
        let all = stream::once(async move { first }).chain(events).chain(done);
        return crate::ctxpolicy::mark(sse_response(all), dropped);
    }

    let (mut text, mut finish, mut usage) = (String::new(), "stop".to_string(), None);
    let (mut lp, mut thinking) = (Value::Null, String::new());
    let mut events = Box::pin(engine_events(upstream, logprobs));
    while let Some(v) = events.next().await {
        let (t, f) = chunk_parts(&v, true);
        thinking.push_str(&chunk_reasoning(&v));
        crate::logprobs::merge(&mut lp, &v["choices"][0]["logprobs"]);
        text.push_str(&t);
        if let Some(f) = f {
            finish = f;
        }
        usage = normalize_usage(&v).or(usage);
    }
    let mut extra = None;
    let message = match &tool {
        Some((fmt, offered, choice)) => {
            let o = tools::parse_output(fmt, &text, offered, &mut || call_id());
            extra = tool_error(&o, choice);
            if o.calls.is_empty() {
                json!({ "role": "assistant", "content": o.content.unwrap_or_default() })
            } else {
                finish = "tool_calls".to_string();
                json!({ "role": "assistant", "content": o.content, "tool_calls": tools::calls_value(&o.calls, false) })
            }
        }
        None => json!({ "role": "assistant", "content": text }),
    };
    let mut message = message;
    if !thinking.is_empty() {
        message["reasoning_content"] = json!(thinking);
    }
    let mut out = json!({ "id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{ "index": 0, "message": message, "finish_reason": finish }] });
    if logprobs.is_some() {
        out["choices"][0]["logprobs"] = lp;
    }
    if let Some(e) = extra {
        out["buriti_tool_call_error"] = json!(e);
    }
    if let Some(u) = usage {
        out["usage"] = u;
    }
    crate::ctxpolicy::mark(Json(out).into_response(), dropped)
}

/// O que há de errado com a resposta de um pedido com ferramentas, para o campo `buriti_tool_call_error` (extensão do
/// Buriti): o texto parecia uma chamada mas não passou na validação, ou `tool_choice` pedia uma chamada e não veio nenhuma.
/// Com `auto` não há decodificação restrita: o JSON do modelo pode vir inválido. `required` e função nomeada são impostos
/// por gramática (D103), mas a resposta ainda pode ser cortada no meio (`max_tokens`, `stop`).
pub(crate) fn tool_error(o: &tools::Outcome, choice: &tools::ToolChoice) -> Option<String> {
    if let Some(e) = &o.error {
        return Some(e.clone());
    }
    let forced = matches!(choice, tools::ToolChoice::Required | tools::ToolChoice::Named(_));
    (forced && o.calls.is_empty()).then(|| "`tool_choice` required a function call, but the answer ended before a complete one (cut by `max_tokens`, a `stop` text or the context).".to_string())
}

/// The event-stream lines of one engine event of a tool stream: the chunks, or, when the event produced none (a call is being
/// buffered, or the end of the text is held back), a comment line so that the connection never stays silent while a long call
/// is written (`tools::clients::KEEPALIVE`, D-CLIENTS).
fn tool_event_lines(chunks: &[Value]) -> Vec<Bytes> {
    let mut out: Vec<Bytes> = chunks.iter().map(sse_line).collect();
    if tools::clients::needs_keepalive(out.len()) {
        out.push(Bytes::from_static(tools::clients::KEEPALIVE));
    }
    out
}

/// A27: the lines of one engine event (`tool_event_lines`), plus a chunk with an empty `delta` when no chunk went out for a while: a comment line keeps
/// the connection open but is not seen by the program that reads the answer.
fn tool_event_pinged(v: &Value, ts: &mut tools::ToolStream, choice: &tools::ToolChoice, include_usage: bool, mk: &dyn Fn(Vec<Value>, Option<Value>) -> Value, quiet: &mut tools::pings::Quiet, now: std::time::Instant) -> Vec<Bytes> {
    let chunks = tool_stream_chunks(v, ts, choice, include_usage, mk);
    let mut lines = tool_event_lines(&chunks);
    if v["choices"][0]["finish_reason"].is_string() {
        quiet.close();
    }
    if quiet.after(!chunks.is_empty(), now) && !tools::pings::plant(8) {
        lines.push(sse_line(&mk(vec![json!({ "index": 0, "delta": {}, "finish_reason": null })], None)));
    }
    lines
}

/// A19: the calls sent in fragments must be what the parser read at the end (same name, same arguments text, same order). They are by construction;
/// this says so when they are not (the same key written twice, an extra member that changes what the parser reads) instead of leaving a client with a
/// call that differs from the one the non-streaming answer would have had.
pub(crate) fn fragment_mismatch(sent: &[tools::incr::Streamed], o: &tools::Outcome) -> Option<String> {
    if o.calls.is_empty() {
        return None; // an invalid answer already carries its own error
    }
    for (i, s) in sent.iter().enumerate() {
        match o.calls.get(i) {
            Some(c) if c.name == s.name && c.arguments == s.args => {}
            _ => return Some(format!("the call {i} was sent in fragments, but the finished answer reads it differently (`{}`)", s.name)),
        }
    }
    None
}

/// Blocos de saída (formato da OpenAI) de um evento do motor num pedido com ferramentas: o texto comum vira `delta.content`
/// ao vivo; ao fim, o resto do texto, um bloco com TODAS as `tool_calls` (cada uma com o `arguments` completo) e o bloco
/// final com `finish_reason` `tool_calls` (ou o do motor, se não houve chamada válida, com `buriti_tool_call_error`).
pub(crate) fn tool_stream_chunks(v: &Value, ts: &mut tools::ToolStream, choice: &tools::ToolChoice, include_usage: bool, mk: &dyn Fn(Vec<Value>, Option<Value>) -> Value) -> Vec<Value> {
    let (text, finish) = chunk_parts(v, true);
    let content = |t: String| json!({ "index": 0, "delta": { "content": t }, "finish_reason": null });
    let mut out = Vec::new();
    let reasoning = chunk_reasoning(v);
    if !reasoning.is_empty() {
        out.push(mk(vec![json!({ "index": 0, "delta": { "reasoning_content": reasoning }, "finish_reason": null })], None));
    }
    if !text.is_empty() {
        let live = ts.feed(&text);
        if !live.is_empty() {
            out.push(mk(vec![content(live)], None));
        }
        let frags = ts.take_fragments();
        if !frags.is_empty() {
            out.push(mk(vec![json!({ "index": 0, "delta": { "tool_calls": tools::incr::frags_value(&frags) }, "finish_reason": null })], None));
        }
    }
    if let Some(f) = finish {
        let done = ts.finish(&mut || call_id());
        if !done.tail.is_empty() {
            out.push(mk(vec![content(done.tail.clone())], None));
        }
        let called = !done.outcome.calls.is_empty();
        // the calls already sent in fragments are not sent again; the others (the layouts that are not streamed, or what came after a call that broke the layout) go whole
        let started = ts.fragment_calls().len();
        if called {
            let mut whole = tools::calls_value(&done.outcome.calls, true);
            if let Value::Array(a) = &mut whole {
                *a = a.split_off(started.min(a.len()));
            }
            if whole.as_array().is_some_and(|a| !a.is_empty()) {
                out.push(mk(vec![json!({ "index": 0, "delta": { "tool_calls": whole }, "finish_reason": null })], None));
            }
        }
        let mut last = mk(vec![json!({ "index": 0, "delta": {}, "finish_reason": if called { "tool_calls".to_string() } else { f } })], None);
        if let Some(e) = tool_error(&done.outcome, choice).or_else(|| fragment_mismatch(ts.fragment_calls(), &done.outcome)) {
            last["buriti_tool_call_error"] = json!(e);
        }
        out.push(last);
    }
    if include_usage {
        if let Some(mut u) = normalize_usage(v) {
            if reuse_plant(3) {
                u.as_object_mut().map(|o| o.remove("prompt_tokens_details")); // planted: the final chunk of the stream loses the field
            }
            out.push(mk(vec![], Some(u)));
        }
    }
    out
}

async fn completions(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let mut body = match parse_body(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad_request(e);
    }
    if let Some(m) = unsupported(&body, false) {
        return oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", m);
    }
    let logprobs = match crate::logprobs::parse_completions(&body) {
        Ok(l) => l,
        Err(e) => return oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let temperature = match parse_temperature(&body) {
        Ok(t) => t,
        Err(e) => return bad_request(e),
    };
    // `prompt`: texto, ou lista de textos (usa o primeiro); listas de tokens não são suportadas
    let prompt = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.first().is_some_and(Value::is_string) => a[0].as_str().unwrap_or("").to_string(),
        _ => return oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", "`prompt` must be a text."),
    };
    let suffix = body.get("suffix").and_then(Value::as_str).map(str::to_string);
    let has_suffix = suffix.is_some();
    let keep = match crate::idle::parse_keep_alive(&body) {
        Ok(k) => k,
        Err(m) => return bad_request(m),
    };
    let adapters = match crate::lora_pick::from_body(&st, &body).await {
        Ok(a) => a,
        Err(e) => return bad_request(crate::errcode::english(&e)),
    };
    let (engine, lease) = match ready_engine_for(&st, body.get("model").and_then(Value::as_str)).await {
        Ok(e) => e,
        Err(r) => return r,
    };
    engine.set_keep_alive(keep);
    let req = CompletionRequest {
        prompt,
        suffix,
        temperature,
        max_tokens: parse_max_tokens(&body),
        stop: parse_stop(&body),
        sampling: SamplingOpts { logprobs, adapters, ..parse_sampling(&body) },
        max_prompt_tokens: resolve_prompt_budget(&body, has_suffix),
    };
    let (id, created, model) = (rand_id("cmpl"), unix_now(), match lease.served() { Some(m) => m, None => model_id(&*st.settings.read().await) });
    let mk = move |choices: Vec<Value>, usage: Option<Value>| {
        let mut c = json!({ "id": id, "object": "text_completion", "created": created, "model": model, "choices": choices });
        if let Some(u) = usage {
            c["usage"] = u;
        }
        c
    };
    let stream_out = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    // "o último vence": registra antes de chamar o motor (para valer também enquanto o pedido ainda espera a vez)
    let ticket = (has_suffix && latest_wins_enabled()).then(|| {
        let key = headers.get(header::USER_AGENT).and_then(|h| h.to_str().ok()).unwrap_or("");
        fim_registry().enter(key)
    });
    let upstream = match &ticket {
        Some(t) => tokio::select! {
            r = engine.complete(req) => r,
            _ = t.inflight.cancel.notified() => return superseded_reply(stream_out, &mk),
        },
        None => engine.complete(req).await,
    };
    let upstream = match upstream {
        Ok(s) => lease.hold(s),
        Err(e) => return engine_failure(e),
    };
    let events = track(engine_events(upstream, logprobs), ticket);

    if stream_out {
        let include_usage = wants_stream_usage(&body);
        let events = events.flat_map(move |v| stream::iter(stream_chunks(&v, false, include_usage, &mk).iter().map(sse_line).collect::<Vec<_>>()));
        return sse_response(events.chain(stream::once(async { Bytes::from_static(b"data: [DONE]\n\n") })));
    }

    let (mut text, mut finish, mut usage) = (String::new(), "stop".to_string(), None);
    let mut events = events;
    let mut lp = Value::Null;
    while let Some(v) = events.next().await {
        let (t, f) = chunk_parts(&v, false);
        crate::logprobs::merge(&mut lp, &v["choices"][0]["logprobs"]);
        text.push_str(&t);
        if let Some(f) = f {
            finish = f;
        }
        usage = normalize_usage(&v).or(usage);
    }
    Json(mk(vec![json!({ "index": 0, "text": text, "logprobs": lp, "finish_reason": finish })], usage)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_compare() {
        assert!(ct_eq("abc", "abc"));
        assert!(!ct_eq("abc", "abd"));
        assert!(!ct_eq("abc", "abcd"));
        assert!(!ct_eq("", "a"));
    }

    #[test]
    fn thinking_switch_is_read_from_chat_template_kwargs_or_the_plain_field() {
        // D173: llama-server's name (what editors send) wins over the plain field; anything that is not a boolean is absent
        assert_eq!(parse_enable_thinking(&json!({})), None);
        // A19: the Granite 4.2 template variable, read from chat_template_kwargs only and only as a boolean
        assert_eq!(parse_truncate_history_thinking(&json!({})), None);
        assert_eq!(parse_truncate_history_thinking(&json!({ "chat_template_kwargs": { "truncate_history_thinking": true } })), Some(true));
        assert_eq!(parse_truncate_history_thinking(&json!({ "chat_template_kwargs": { "truncate_history_thinking": false } })), Some(false));
        assert_eq!(parse_truncate_history_thinking(&json!({ "chat_template_kwargs": { "truncate_history_thinking": "true" } })), None);
        assert_eq!(parse_truncate_history_thinking(&json!({ "truncate_history_thinking": true })), None, "not a top-level field");
        assert_eq!(parse_truncate_history_thinking(&json!({ "chat_template_kwargs": { "other_variable": true } })), None);
        assert_eq!(parse_sampling(&json!({ "chat_template_kwargs": { "truncate_history_thinking": true } })).truncate_history_thinking, Some(true));
        assert_eq!(parse_sampling(&json!({})).truncate_history_thinking, None);
        assert_eq!(parse_enable_thinking(&json!({ "chat_template_kwargs": { "enable_thinking": false } })), Some(false));
        assert_eq!(parse_enable_thinking(&json!({ "chat_template_kwargs": { "enable_thinking": true }, "enable_thinking": false })), Some(true));
        assert_eq!(parse_enable_thinking(&json!({ "enable_thinking": false })), Some(false));
        assert_eq!(parse_enable_thinking(&json!({ "chat_template_kwargs": { "enable_thinking": "no" }, "enable_thinking": null })), None);
        assert_eq!(parse_enable_thinking(&json!({ "chat_template_kwargs": null })), None);
        assert_eq!(parse_sampling(&json!({ "chat_template_kwargs": { "enable_thinking": false } })).enable_thinking, Some(false));
    }

    #[test]
    fn thinking_switch_understands_the_other_api_spellings() {
        // D198: reasoning_effort / thinking / reasoning; the explicit template kwargs and the plain field keep priority
        let p = |v: Value| parse_enable_thinking(&v);
        assert_eq!(p(json!({ "reasoning_effort": "none" })), Some(false));
        assert_eq!(p(json!({ "reasoning_effort": "None" })), Some(false));
        for e in ["minimal", "low", "medium", "high", "xhigh"] {
            assert_eq!(p(json!({ "reasoning_effort": e })), Some(true), "{e}");
        }
        assert_eq!(p(json!({ "reasoning_effort": "banana" })), None);
        assert_eq!(p(json!({ "reasoning_effort": 3 })), None);
        assert_eq!(p(json!({ "thinking": { "type": "disabled" } })), Some(false));
        assert_eq!(p(json!({ "thinking": { "type": "enabled", "budget_tokens": 100 } })), Some(true));
        assert_eq!(p(json!({ "thinking": false })), Some(false));
        assert_eq!(p(json!({ "thinking": { "type": "other" } })), None);
        assert_eq!(p(json!({ "reasoning": { "effort": "none" } })), Some(false));
        assert_eq!(p(json!({ "reasoning": { "enabled": false } })), Some(false));
        assert_eq!(p(json!({ "reasoning": { "enabled": true, "effort": "none" } })), Some(true));
        // priority
        assert_eq!(p(json!({ "reasoning_effort": "none", "chat_template_kwargs": { "enable_thinking": true } })), Some(true));
        assert_eq!(p(json!({ "reasoning_effort": "high", "enable_thinking": false })), Some(false));
        assert_eq!(p(json!({ "reasoning_effort": "high", "thinking": { "type": "disabled" } })), Some(false));
        assert_eq!(parse_sampling(&json!({ "reasoning_effort": "none" })).enable_thinking, Some(false));
    }

    #[test]
    fn a69_temperature_outside_zero_to_two_is_refused() {
        for bad in [json!(-5), json!(-0.01), json!(2.01), json!("0.7"), json!(true), json!([1])] {
            assert!(parse_temperature(&json!({ "temperature": bad.clone() })).is_err(), "{bad} was accepted");
        }
        assert_eq!(parse_temperature(&json!({ "temperature": 0 })), Ok(Some(0.0)));
        assert_eq!(parse_temperature(&json!({ "temperature": 2 })), Ok(Some(2.0)));
        assert_eq!(parse_temperature(&json!({ "temperature": null })), Ok(None));
        assert_eq!(parse_temperature(&json!({})), Ok(None));
    }

    #[test]
    fn parses_and_clamps_sampling_options() {
        let o = parse_sampling(&json!({ "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1, "frequency_penalty": 0.5, "presence_penalty": -0.5, "seed": 123 }));
        assert_eq!((o.top_p, o.top_k, o.min_p, o.repeat_penalty, o.seed), (Some(0.9), Some(40), Some(0.05), Some(1.1), Some(123)));
        assert_eq!((o.frequency_penalty, o.presence_penalty), (Some(0.5), Some(-0.5)));
        let o = parse_sampling(&json!({ "top_p": 7, "top_k": -3, "min_p": -1, "repeat_penalty": 0, "frequency_penalty": 9, "presence_penalty": -9, "seed": -1 }));
        assert_eq!((o.top_p, o.top_k, o.min_p, o.repeat_penalty), (Some(1.0), Some(0), Some(0.0), None));
        assert_eq!((o.frequency_penalty, o.presence_penalty), (Some(2.0), Some(-2.0)));
        assert_eq!(o.seed, Some(u64::MAX)); // semente negativa vale como número, não derruba o pedido
        let o = parse_sampling(&json!({ "top_p": null, "temperature": 0.5 }));
        assert!(o.top_p.is_none() && o.seed.is_none());
    }

    #[test]
    fn prompt_budget_default_override_and_clamp() {
        let none = json!({});
        assert_eq!(resolve_prompt_budget(&none, true), Some(engine::FIM_DEFAULT_PROMPT_TOKENS));
        assert_eq!(resolve_prompt_budget(&none, false), None); // sem suffix só vale o contexto
        assert_eq!(resolve_prompt_budget(&json!({ "max_prompt_tokens": 2000 }), true), Some(2000));
        assert_eq!(resolve_prompt_budget(&json!({ "max_prompt_tokens": 2000 }), false), Some(2000));
        assert_eq!(resolve_prompt_budget(&json!({ "max_prompt_tokens": 1 }), true), Some(engine::MIN_PROMPT_TOKENS));
        assert_eq!(resolve_prompt_budget(&json!({ "max_prompt_tokens": 0 }), true), Some(engine::MIN_PROMPT_TOKENS));
        assert_eq!(resolve_prompt_budget(&json!({ "max_prompt_tokens": u64::MAX }), true), Some(engine::MAX_PROMPT_TOKENS));
        // lixo vale como ausente (não derruba o pedido)
        for bad in [json!(null), json!(-5), json!("x"), json!(1.5)] {
            assert_eq!(resolve_prompt_budget(&json!({ "max_prompt_tokens": bad }), true), Some(engine::FIM_DEFAULT_PROMPT_TOKENS));
        }
    }

    fn leaked_registry() -> &'static FimRegistry {
        Box::leak(Box::new(FimRegistry::default()))
    }

    #[test]
    fn latest_wins_only_supersedes_requests_that_have_not_produced() {
        let r = leaked_registry();
        let a = r.enter("editor");
        let b = r.enter("editor");
        assert!(a.inflight.superseded.load(Ordering::SeqCst), "o pedido velho que ainda espera tem de ser substituído");
        assert!(!b.inflight.superseded.load(Ordering::SeqCst));
        // b já produziu texto: um pedido novo NÃO o cancela
        b.inflight.produced.store(true, Ordering::SeqCst);
        let c = r.enter("editor");
        assert!(!b.inflight.superseded.load(Ordering::SeqCst), "quem já respondeu termina");
        assert!(!c.inflight.superseded.load(Ordering::SeqCst));
        // outro cliente (outro User-Agent) nunca é afetado
        let d = r.enter("outro-programa");
        assert!(!c.inflight.superseded.load(Ordering::SeqCst) && !d.inflight.superseded.load(Ordering::SeqCst));
    }

    #[test]
    fn tickets_leave_the_registry_when_dropped() {
        let r = leaked_registry();
        let a = r.enter("x");
        let b = r.enter("x");
        drop(a);
        assert_eq!(r.map.lock().unwrap()["x"].len(), 1);
        drop(b);
        assert!(r.map.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn superseded_stream_ends_even_while_the_engine_is_silent() {
        // o motor ainda não mandou nada (fila ou prefill): o fluxo encerra assim que chega o pedido novo
        let r = leaked_registry();
        let old = track(stream::pending::<Value>(), Some(r.enter("x")));
        let _new = r.enter("x");
        let out = tokio::time::timeout(std::time::Duration::from_secs(2), old.collect::<Vec<_>>()).await.expect("o fluxo substituído deveria encerrar");
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn stream_that_already_produced_text_keeps_going() {
        let r = leaked_registry();
        let t = r.enter("x");
        let inflight = t.inflight.clone();
        let first = json!({ "choices": [{ "index": 0, "text": "ab", "finish_reason": null }] });
        let mut old = track(stream::iter(vec![first]).chain(stream::pending()), Some(t));
        assert!(old.next().await.is_some());
        let _new = r.enter("x");
        assert!(!inflight.superseded.load(Ordering::SeqCst));
        // continua vivo (esperando o motor), não foi encerrado
        assert!(tokio::time::timeout(std::time::Duration::from_millis(100), old.next()).await.is_err());
    }

    #[test]
    fn superseded_reply_is_an_empty_valid_completion() {
        let mk = |choices: Vec<Value>, _u: Option<Value>| json!({ "id": "x", "choices": choices });
        assert_eq!(superseded_reply(false, &mk).status(), StatusCode::OK);
        assert_eq!(superseded_reply(true, &mk).status(), StatusCode::OK);
    }

    #[test]
    fn body_errors_are_openai_shaped() {
        assert!(parse_body(b"{\"a\":1}").is_ok());
        for bad in [&b"not json"[..], b"[1,2]", b"", b"\"x\""] {
            let r = parse_body(bad).unwrap_err();
            assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        }
    }

    fn mk_test(choices: Vec<Value>, usage: Option<Value>) -> Value {
        let mut c = json!({ "id": "x", "choices": choices });
        if let Some(u) = usage {
            c["usage"] = u;
        }
        c
    }

    /// Fluxo do llama-server escrito à mão: texto, bloco com `finish_reason` e, por último, o bloco de `usage` com
    /// `choices: []` (e `timings`, que não deve vazar). Passa pelo mesmo `sse_events` + `stream_chunks` do servidor.
    async fn run_stream(sse: &str, chat: bool, include_usage: bool) -> Vec<Value> {
        let input: engine::ByteStream = Box::pin(stream::iter(vec![Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(sse.to_string()))]));
        sse_events(input).flat_map(|v| stream::iter(stream_chunks(&v, chat, include_usage, &mk_test))).collect().await
    }

    const LLAMA_CHAT: &str = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Ol\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2,\"total_tokens\":11},\"timings\":{\"predicted_n\":2}}\n\n",
        "data: [DONE]\n\n"
    );

    #[tokio::test]
    async fn usage_chunk_only_with_include_usage() {
        // sem include_usage: nada de usage, mesmo que o motor mande
        let out = run_stream(LLAMA_CHAT, true, false).await;
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|c| c.get("usage").is_none()));
        // com include_usage: bloco extra, depois do finish_reason, com choices vazio e só os 3 campos
        let out = run_stream(LLAMA_CHAT, true, true).await;
        assert_eq!(out.len(), 3);
        assert_eq!(out[1]["choices"][0]["finish_reason"], "stop");
        assert_eq!(out[2]["choices"], json!([]));
        assert_eq!(out[2]["usage"], json!({ "prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11 }));
        assert!(out[2].get("timings").is_none());
    }

    #[tokio::test]
    async fn logprobs_pass_through_the_stream_and_are_trimmed() {
        // an entry-only chunk (no text yet), then text with entries, then the end; llama-server sends more alternatives than 0
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":null,\"logprobs\":{\"content\":[{\"token\":\"a\",\"top_logprobs\":[1]}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ab\"},\"finish_reason\":null,\"logprobs\":{\"content\":[{\"token\":\"b\",\"top_logprobs\":[2]}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let run = |chat: bool, n: Option<usize>| {
            let input: engine::ByteStream = Box::pin(stream::iter(vec![Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(sse.to_string()))]));
            super::engine_events(input, n).flat_map(move |v| stream::iter(stream_chunks(&v, chat, false, &mk_test))).collect::<Vec<_>>()
        };
        let out = run(true, Some(0)).await;
        assert_eq!(out.len(), 3, "the chunk that only carries logprobs is not dropped");
        assert_eq!(out[0]["choices"][0]["logprobs"], json!({ "content": [{ "token": "a", "top_logprobs": [] }] }));
        assert_eq!(out[1]["choices"][0]["delta"]["content"], "ab");
        assert!(out[2]["choices"][0].get("logprobs").is_none(), "no logprobs key when there is nothing to say");
        let out = run(true, Some(1)).await;
        assert_eq!(out[1]["choices"][0]["logprobs"]["content"][0]["top_logprobs"], json!([2]));
        // completions keep the `logprobs` key (null when absent), as before D91
        let out = run(false, Some(1)).await;
        assert!(out[0]["choices"][0]["logprobs"].is_object());
        assert!(out.last().unwrap()["choices"][0].as_object().unwrap().contains_key("logprobs"));
    }

    #[tokio::test]
    async fn usage_rides_on_the_final_native_chunk() {
        // motor próprio: finish_reason e usage no MESMO bloco -> dois blocos de saída (finish, depois usage)
        let native = "data: {\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":6,\"total_tokens\":10}}\n\n";
        let out = run_stream(native, false, true).await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["choices"][0]["finish_reason"], "length");
        assert!(out[0].get("usage").is_none());
        assert_eq!(out[1]["usage"]["total_tokens"], 10);
        assert_eq!(run_stream(native, false, false).await.len(), 1);
    }

    #[test]
    fn usage_helpers() {
        assert_eq!(normalize_usage(&json!({ "usage": { "prompt_tokens": 3, "completion_tokens": 4 } })), Some(json!({ "prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7 })));
        assert!(normalize_usage(&json!({ "usage": null })).is_none());
        assert!(normalize_usage(&json!({ "usage": { "prompt_tokens": "a", "completion_tokens": 1 } })).is_none());
        assert!(normalize_usage(&json!({ "choices": [] })).is_none());
        assert!(wants_stream_usage(&json!({ "stream_options": { "include_usage": true } })));
        assert!(!wants_stream_usage(&json!({ "stream_options": { "include_usage": false } })));
        assert!(!wants_stream_usage(&json!({ "stream_options": null })));
        assert!(!wants_stream_usage(&json!({ "stream": true })));
    }

    #[test]
    fn parses_messages_and_rejects_unsupported() {
        let v = json!({ "messages": [
            { "role": "system", "content": "s" },
            { "role": "user", "content": [{ "type": "text", "text": "a" }, { "type": "text", "text": "b" }] },
            { "role": "assistant", "content": null } ] });
        let m = parse_messages(&v).unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(m[1].content, "ab");
        assert_eq!(m[2].content, "");
        assert!(parse_messages(&json!({ "messages": [{ "role": "tool", "content": "x" }] })).is_err());
        assert!(parse_messages(&json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url" }] }] })).is_err());
        let mut b = json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": "hi" }, { "type": "input_audio", "input_audio": { "data": "UklGRg==", "format": "wav" } }] }] });
        assert_eq!(take_audios(&mut b).unwrap(), vec![(0, b"RIFF".to_vec())]);
        assert_eq!(b["messages"][0]["content"].as_array().unwrap().len(), 1);
        let mut mp3 = json!({ "messages": [{ "role": "user", "content": [{ "type": "input_audio", "input_audio": { "data": "UklGRg==", "format": "mp3" } }] }] });
        assert!(take_audios(&mut mp3).unwrap_err().contains("wav"));
        assert!(parse_messages(&json!({ "messages": [] })).is_err());
        // `tools` vale no chat (D79) e continua recusado em /v1/completions; `functions` (formato antigo) é recusado nos dois
        assert!(unsupported(&json!({ "tools": [{ "type": "function" }] }), true).is_none());
        assert!(unsupported(&json!({ "tools": [{ "type": "function" }] }), false).is_some());
        assert!(unsupported(&json!({ "functions": [{ "name": "f" }] }), true).is_some());
        assert!(unsupported(&json!({ "tools": [], "n": 1 }), false).is_none());
        assert!(unsupported(&json!({ "n": 2 }), true).is_some());
        assert_eq!(parse_stop(&json!({ "stop": "x" })), vec!["x".to_string()]);
        assert_eq!(parse_stop(&json!({ "stop": ["a", "b"] })).len(), 2);
    }

    // ---- ferramentas (D79): o fluxo como o motor próprio o manda, passando pelo mesmo `tool_stream_chunks` do servidor

    fn qwen_fmt() -> tools::ToolFormat {
        tools::ToolFormat::Hermes { qwen3: false, double_braces: true, default_system: None }
    }

    /// Eventos do motor: um por pedaço de texto e o último com `finish_reason` (e `usage`).
    fn engine_events(pieces: &[&str], finish: &str) -> Vec<Value> {
        let mut v: Vec<Value> = pieces.iter().map(|p| json!({ "choices": [{ "index": 0, "delta": { "content": p }, "finish_reason": null }] })).collect();
        v.push(json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": finish }], "usage": { "prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12 } }));
        v
    }

    fn run_tool_stream(pieces: &[&str], finish: &str, choice: tools::ToolChoice, usage: bool) -> Vec<Value> {
        let mut ts = tools::ToolStream::new(&qwen_fmt(), &["get_weather".to_string()]);
        engine_events(pieces, finish).iter().flat_map(|e| tool_stream_chunks(e, &mut ts, &choice, usage, &mk_test)).collect()
    }

    fn live_content(chunks: &[Value]) -> String {
        chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect()
    }

    #[test]
    fn tool_stream_emits_text_live_then_the_whole_call() {
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let text = format!("Vou ver.\n{call}");
        let pieces: Vec<String> = text.chars().map(String::from).collect();
        let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let out = run_tool_stream(&pieces, "stop", tools::ToolChoice::Auto, true);
        assert_eq!(live_content(&out), "Vou ver.", "o texto antes da chamada sai ao vivo e a marca da chamada nunca vaza");
        // 1 bloco com TODAS as chamadas (arguments inteiro, texto JSON), depois o final, depois o usage
        let n = out.len();
        let calls = &out[n - 3]["choices"][0]["delta"]["tool_calls"];
        assert_eq!(calls.as_array().unwrap().len(), 1);
        assert_eq!((calls[0]["index"].clone(), calls[0]["type"].clone(), calls[0]["function"]["name"].clone()), (json!(0), json!("function"), json!("get_weather")));
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(out[n - 2]["choices"][0]["finish_reason"], "tool_calls");
        assert!(out[n - 2].get("buriti_tool_call_error").is_none());
        assert_eq!(out[n - 1]["choices"], json!([]));
        assert_eq!(out[n - 1]["usage"]["total_tokens"], 12);
        // ninguém mais leva finish_reason, e sem include_usage o bloco de usage não existe
        assert_eq!(out.iter().filter(|c| c["choices"][0]["finish_reason"].is_string()).count(), 1);
        assert_eq!(run_tool_stream(&pieces, "stop", tools::ToolChoice::Auto, false).len(), n - 1);
    }

    #[test]
    fn tool_stream_invalid_json_returns_raw_text_with_a_flag() {
        let out = run_tool_stream(&["Ok.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "], "length", tools::ToolChoice::Auto, false);
        assert_eq!(live_content(&out), "Ok.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": ");
        let last = out.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "length", "sem chamada válida vale o motivo do motor");
        assert!(last["buriti_tool_call_error"].as_str().unwrap().contains("JSON"));
        assert!(out.iter().all(|c| c["choices"][0]["delta"].get("tool_calls").is_none()), "nunca inventa uma chamada");
        // função que não foi oferecida: também texto cru + aviso
        let out = run_tool_stream(&["<tool_call>{\"name\":\"apagar_tudo\",\"arguments\":{}}</tool_call>"], "stop", tools::ToolChoice::Auto, false);
        assert!(out.last().unwrap()["buriti_tool_call_error"].as_str().unwrap().contains("apagar_tudo"));
        assert!(out.iter().all(|c| c["choices"][0]["delta"].get("tool_calls").is_none()));
    }

    #[test]
    fn tool_choice_required_flags_a_text_only_answer() {
        let required = run_tool_stream(&["Paris faz 20 graus."], "stop", tools::ToolChoice::Required, false);
        assert_eq!(live_content(&required), "Paris faz 20 graus.");
        assert!(required.last().unwrap()["buriti_tool_call_error"].as_str().unwrap().contains("tool_choice"));
        // auto: texto puro é uma resposta normal, sem aviso
        let auto = run_tool_stream(&["Paris faz 20 graus."], "stop", tools::ToolChoice::Auto, false);
        assert!(auto.last().unwrap().get("buriti_tool_call_error").is_none());
        assert_eq!(auto.last().unwrap()["choices"][0]["finish_reason"], "stop");
        let named = tools::Outcome { content: Some("x".into()), calls: vec![], error: None };
        assert!(tool_error(&named, &tools::ToolChoice::Named("f".into())).is_some());
        assert!(tool_error(&named, &tools::ToolChoice::None).is_none());
    }

    /// A27: a held call also puts a chunk with an empty `delta` on the wire after a while, and nothing of the unfinished call. Planted bugs
    /// `BURITI_PLANT_A27_PING=1` and `8`.
    #[test]
    fn a_held_call_sends_an_empty_delta_chunk_now_and_then() {
        let pieces = ["Ok.\n", "<tool_call>", "\n{\"arguments\": {\"city\": \"Paris\"}, ", "\"name\": \"get_weather\"}", "\n</tool_call>"];
        let run = |every: Option<std::time::Duration>| {
            let mut ts = tools::ToolStream::new(&qwen_fmt(), &["get_weather".to_string()]);
            ts.stream_fragments(call_id);
            let mut quiet = tools::pings::Quiet::new();
            if let Some(d) = every {
                quiet.set_every(d);
            }
            let now = std::time::Instant::now();
            let mut chunks: Vec<Value> = Vec::new();
            for e in engine_events(&pieces, "stop") {
                for line in tool_event_pinged(&e, &mut ts, &tools::ToolChoice::Auto, false, &mk_test, &mut quiet, now) {
                    if let Some(j) = std::str::from_utf8(&line).unwrap().strip_prefix("data: ") {
                        chunks.push(serde_json::from_str(j.trim()).unwrap());
                    }
                }
            }
            chunks
        };
        let is_ping = |c: &&Value| c["choices"][0]["delta"] == json!({}) && c["choices"][0]["finish_reason"].is_null();
        let chunks = run(Some(std::time::Duration::ZERO));
        assert!(chunks.iter().filter(is_ping).count() >= 3, "{chunks:?}");
        let calls: Vec<&Value> = chunks.iter().filter(|c| c["choices"][0]["delta"].get("tool_calls").is_some()).collect();
        assert_eq!(calls.len(), 1, "one whole call: {chunks:?}");
        assert!(!is_ping(&chunks.last().unwrap()));
        assert_eq!(run(None).iter().filter(is_ping).count(), 0, "a fast answer has no ping");
    }

    /// D-CLIENTS: while a call is buffered (nothing to show) every engine event still puts SOMETHING on the wire, a comment line, so that
    /// a client with an idle timeout does not close the connection during a long call. Planted bug 32 (`BURITI_PLANT_CLIENTS=32`,
    /// run the compiled test executable with it): the comment is never sent and this test fails.
    #[test]
    fn a_buffered_tool_call_keeps_the_connection_alive() {
        let pieces = ["Ok.\n", "<tool_call>", "\n{\"name\": \"get_weather\", ", "\"arguments\": {\"city\": \"Paris\"}}", "\n</tool_call>"];
        let mut ts = tools::ToolStream::new(&qwen_fmt(), &["get_weather".to_string()]);
        let mut per_event: Vec<Vec<String>> = Vec::new();
        for e in engine_events(&pieces, "stop") {
            let lines = tool_event_lines(&tool_stream_chunks(&e, &mut ts, &tools::ToolChoice::Auto, false, &mk_test));
            per_event.push(lines.iter().map(|b| String::from_utf8(b.to_vec()).unwrap()).collect());
        }
        let comment = String::from_utf8(tools::clients::KEEPALIVE.to_vec()).unwrap();
        // "<tool_call>" and the three pieces after it are buffered: one comment line each, and nothing else
        for i in 1..5 {
            assert_eq!(per_event[i], vec![comment.clone()], "event {i}");
        }
        // the text before the call came out live as data; the last event has the call and the final chunk, no comment
        assert!(per_event[0].len() == 1 && per_event[0][0].starts_with("data: "), "{:?}", per_event[0]);
        let last = per_event.last().unwrap();
        assert!(last.len() >= 2 && last.iter().all(|l| l.starts_with("data: ")), "{last:?}");
        assert!(comment.starts_with(':') && comment.ends_with("\n\n"));
    }
}

#[cfg(test)]
#[path = "api_http_tests.rs"]
mod api_http_tests;

#[cfg(test)]
#[path = "openai_a44_tests.rs"]
mod openai_a44_tests;
