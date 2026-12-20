//! The owner's side of "Machines": the helpers this computer knows, the plan of a split, start, stop and status (ROADMAP items 77 and 79,
//! round a23). OWNER ONLY: the network gate lists `/api/machines/*` as a management path (loopback only) and every handler checks again.
//!
//! The helper side is `stage_service.rs`; the client is `stage_client.rs`; the loop is `pipeline_run.rs`. The contract of every route is in
//! the decision text of the round; the shapes are built here with `json!` so they are easy to read:
//!
//! - `GET  /api/machines/devices`  this computer, the known helpers with a live probe, the devices that paired TO this computer;
//! - `POST /api/machines/pair`     `{host, port?, pin, name?}` pairs with a helper (the PIN shown there) and remembers it (memory only);
//! - `POST /api/machines/forget`   `{device_id}`;
//! - `POST /api/machines/plan`     `{model, ctx, helpers: [{device_id, tokens_per_s?}]}` -> `{ok, plan | refusal, devices, ...}`;
//! - `POST /api/machines/start`    same body; plans again, then opens the stages in the background;
//! - `POST /api/machines/stop`;
//! - `GET  /api/machines/status`   `{state, plan, stage_health, tps_estimate, ...}`.
//!
//! The link used by the plan: every hop of this orchestrator goes through THIS computer (stage k answers here, and the answer is sent on to
//! stage k+1), so the link between two helpers is composed from the two measured links to this computer (round trips added, the smaller
//! throughput). The speed of a device is the number the caller gives or an ESTIMATE from its thread count (decoding is bound by memory
//! bandwidth; 3 GB/s per thread up to 4 threads is a rough number, not a measurement), and the answer says which one it used.

use std::{sync::Mutex, time::Duration};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    errcode::{coded, coded_owned},
    pipeline_run::{self, BuildArgs, Split, StageInfo, Stats, Target},
    pipeplan::{self, Device, Link, Outcome, PipePlan, Refusal},
    server::Shared,
    stage_client::{self, RemoteSpec, StageErr},
};

type ApiErr = (StatusCode, String);

/// Test-only planted defects (`BURITI_PLANT_A23_MACHINES=<n>`). Always false in the program.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_MACHINES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone)]
struct Helper {
    device_id: String,
    name: String,
    host: String,
    port: u16,
    token: String,
}

impl Helper {
    fn spec(&self) -> RemoteSpec {
        RemoteSpec { name: self.name.clone(), base: format!("http://{}:{}", self.host, self.port), token: self.token.clone() }
    }
}

static HELPERS: Mutex<Vec<Helper>> = Mutex::new(Vec::new());

fn helpers() -> std::sync::MutexGuard<'static, Vec<Helper>> {
    HELPERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the owner sees while the stages open.
#[derive(Clone, Default)]
struct Starting {
    /// `stopped`, `starting`, `ready`, `error`
    state: &'static str,
    message: Option<String>,
    plan: Option<Value>,
    model: Option<String>,
}

static START: Mutex<Starting> = Mutex::new(Starting { state: "stopped", message: None, plan: None, model: None });

fn start_state() -> std::sync::MutexGuard<'static, Starting> {
    START.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/machines/devices", get(devices))
        .route("/machines/pair", post(pair))
        .route("/machines/forget", post(forget))
        .route("/machines/plan", post(plan))
        .route("/machines/start", post(start))
        .route("/machines/stop", post(stop))
        .route("/machines/status", get(status))
}

fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(1) {
        return Err((StatusCode::FORBIDDEN, coded("err_machines_owner", &[], "Machines can only be managed on the computer that runs Buriti.")));
    }
    Ok(())
}

fn this_name() -> String {
    std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && s.len() <= 64).unwrap_or_else(|| "This computer".to_string())
}

// ------------------------------------------------------------------------------------------------ devices

async fn devices(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let (total, avail) = crate::stage_service::ram();
    // the catalog id of the model chosen in Settings (the plan wants an id, not a path) and its context, for the Machines page
    let (cur_model, cur_ctx) = {
        let s = st.settings.read().await;
        let path = s.model_path.replace('\\', "/");
        let id = crate::catalog::CATALOG.iter().find(|e| !e.embedding && !path.is_empty() && (path == e.file || path.ends_with(&format!("/{}", e.file.replace('\\', "/")))));
        (id.map(|e| e.id), s.ctx_size)
    };
    let list: Vec<Helper> = helpers().clone();
    let mut tasks = Vec::new();
    for h in list {
        tasks.push(tokio::spawn(async move {
            let r = stage_client::info(&h.spec(), Duration::from_secs(3)).await;
            (h, r)
        }));
    }
    let mut out = Vec::new();
    for t in tasks {
        let Ok((h, r)) = t.await else { continue };
        out.push(match r {
            Ok((v, rtt)) => json!({
                "device_id": h.device_id, "name": h.name, "host": h.host, "port": h.port, "online": true, "rtt_ms": (rtt * 10.0).round() / 10.0,
                "ram_total_mb": v["ram_total_mb"], "ram_free_mb": v["ram_free_mb"], "threads": v["threads"], "models": v["models"],
                "busy": v["has_session"], "error": Value::Null,
            }),
            Err(e) => json!({
                "device_id": h.device_id, "name": h.name, "host": h.host, "port": h.port, "online": false, "rtt_ms": Value::Null,
                "ram_total_mb": Value::Null, "ram_free_mb": Value::Null, "threads": Value::Null, "models": [], "busy": false, "error": e.message(),
            }),
        });
    }
    Ok(Json(json!({
        "this": {
            "device_id": "self", "name": this_name(), "ram_total_mb": total, "ram_free_mb": avail,
            "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        },
        "network_on": crate::lan::is_on(),
        "model": cur_model,
        "ctx": cur_ctx,
        "helpers": out,
        "clients": crate::lan::paired_devices(),
    })))
}

#[derive(Deserialize)]
struct PairReq {
    host: String,
    #[serde(default)]
    port: Option<u16>,
    pin: String,
    #[serde(default)]
    name: String,
}

async fn pair(headers: HeaderMap, Json(req): Json<PairReq>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let pin = req.pin.trim().to_string();
    if pin.is_empty() || pin.len() > 16 {
        return Err((StatusCode::BAD_REQUEST, coded("err_linktest_pin", &[], "The PIN shown on the other computer is wrong.")));
    }
    let (ip, port) = crate::linktest::target(&req.host, req.port)?;
    let addr = format!("{ip}:{port}");
    let token = tokio::time::timeout(Duration::from_secs(20), stage_client::pair(&addr, &pin))
        .await
        .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, coded_owned("err_linktest_unreachable", vec![addr.clone()], format!("The other computer at {addr} did not answer in time."))))?
        .map_err(|e| (StatusCode::BAD_GATEWAY, e))?;
    let name = {
        let n = req.name.trim();
        if n.is_empty() || n.len() > 48 || n.chars().any(|c| c.is_control()) {
            ip.to_string()
        } else {
            n.to_string()
        }
    };
    let h = Helper { device_id: crate::stage_service::new_id(), name, host: ip.to_string(), port, token };
    let v = json!({ "device_id": h.device_id, "name": h.name, "host": h.host, "port": h.port });
    let mut l = helpers();
    l.retain(|x| !(x.host == h.host && x.port == h.port));
    l.push(h);
    Ok(Json(v))
}

#[derive(Deserialize)]
struct ForgetReq {
    device_id: String,
}

async fn forget(headers: HeaderMap, Json(req): Json<ForgetReq>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let mut l = helpers();
    let n = l.len();
    l.retain(|h| h.device_id != req.device_id);
    Ok(Json(json!({ "removed": n != l.len() })))
}

// ------------------------------------------------------------------------------------------------ the plan

#[derive(Deserialize, Clone)]
struct HelperRef {
    device_id: String,
    #[serde(default)]
    tokens_per_s: Option<f64>,
}

#[derive(Deserialize, Clone)]
struct PlanReq {
    model: String,
    #[serde(default)]
    ctx: Option<u32>,
    #[serde(default)]
    helpers: Vec<HelperRef>,
    /// the speed of this computer, when the caller knows it (tokens per second of the FULL model)
    #[serde(default)]
    self_tokens_per_s: Option<f64>,
    /// how long to wait for ONE call to a helper before it counts as gone (default 300 s: a prefill chunk on a slow computer); 2 to 3600
    #[serde(default)]
    call_timeout_secs: Option<u64>,
}

struct ModelInfo {
    id: String,
    name: String,
    path: std::path::PathBuf,
    sha256: String,
    size: u64,
    n_layer: usize,
    cost: pipeplan::ModelCost,
    n_ctx_train: u32,
}

fn read_model(st: &Shared, id: &str) -> Result<ModelInfo, ApiErr> {
    let missing = || (StatusCode::NOT_FOUND, coded_owned("err_machines_model", vec![id.to_string()], format!("The model '{id}' is not on this computer. Download it in Models first (every computer needs its own copy).")));
    let (name, file, sha, size) = {
        #[cfg(test)]
        let t = crate::stage_service::test_model_info(id);
        #[cfg(not(test))]
        let t: Option<(String, std::path::PathBuf, String, u64)> = None;
        match t {
            Some((n, p, s, z)) => (n, p, s, z),
            None => {
                let e = crate::catalog::CATALOG.iter().find(|e| e.id == id && !e.embedding).ok_or_else(missing)?;
                (e.name.to_string(), st.paths.models.join(e.file), e.sha256.to_string(), e.size)
            }
        }
    };
    if !file.is_file() {
        return Err(missing());
    }
    let g = crate::native::gguf::Gguf::open_header(&file).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, coded_owned("err_machines_file", vec![e.clone()], format!("The model file could not be read: {}", crate::errcode::english(&e)))))?;
    let arch = g.meta.get("general.architecture").and_then(crate::native::gguf::Value::as_str).unwrap_or("?").to_string();
    crate::native::model::stage::check_arch(&arch).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, coded_owned("err_stage_load", vec![e.clone()], format!("This model cannot be split: {e}"))))?;
    let cost = crate::stage_service::model_cost(&g).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, coded_owned("err_machines_file", vec![e.clone()], format!("The model file could not be read: {e}"))))?;
    let n_ctx_train = g.meta.get(&format!("{arch}.context_length")).and_then(crate::native::gguf::Value::as_u64).unwrap_or(4096).min(u32::MAX as u64) as u32;
    Ok(ModelInfo { id: id.to_string(), name, path: file, sha256: sha, size, n_layer: cost.layers.len(), cost, n_ctx_train })
}

/// Rough decoding speed from the thread count (memory-bandwidth bound): an ESTIMATE, labelled as such in the answer.
fn estimate_tps(threads: usize, model_bytes: u64) -> f64 {
    let gbps = 3.0 * threads.clamp(1, 4) as f64;
    (gbps / (model_bytes.max(1) as f64 / 1e9)).clamp(0.05, 1000.0)
}

struct Planned {
    outcome: Outcome,
    model: ModelInfo,
    ctx: u32,
    /// in plan order: index 0 is this computer, then the chosen helpers in the order the caller gave
    used: Vec<Helper>,
    devices: Vec<Value>,
    speed_source: &'static str,
}

async fn make_plan(st: &Shared, req: &PlanReq) -> Result<Planned, ApiErr> {
    let model = read_model(st, &req.model)?;
    let ctx = req.ctx.unwrap_or(4096).clamp(256, 131_072).min(model.n_ctx_train.max(256));
    let total_bytes: u64 = model.cost.layers.iter().map(|l| l.weight_bytes).sum::<u64>() + model.cost.head_bytes;
    let (total, avail) = crate::stage_service::ram();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut speed_source = "estimate";
    let self_tps = match req.self_tokens_per_s.filter(|v| v.is_finite() && *v > 0.0) {
        Some(v) => {
            speed_source = "given";
            v
        }
        None => estimate_tps(threads, total_bytes),
    };
    let mut devs = vec![Device { name: this_name(), ram_total_mb: Some(total), ram_free_mb: avail.unwrap_or(total / 2), tokens_per_s: self_tps, prefill_tokens_per_s: None, link_to_next: None, holds_chat: true }];
    let mut shown = vec![json!({ "device_id": "self", "name": devs[0].name, "ram_free_mb": devs[0].ram_free_mb, "tokens_per_s": self_tps })];
    let mut used: Vec<Helper> = Vec::new();
    let mut prev: Option<(f64, f64)> = Some((0.0, 10_000.0)); // (rtt, mbit) from this computer to the previous device (itself: free)
    for r in &req.helpers {
        let h = helpers().iter().find(|h| h.device_id == r.device_id).cloned().ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_machines_unknown", &[], "That computer is not in the list. Pair with it again.")))?;
        if used.iter().any(|u| u.device_id == h.device_id) {
            return Err((StatusCode::BAD_REQUEST, coded("err_machines_dup", &[], "The same computer was chosen twice.")));
        }
        let spec = h.spec();
        let (v, _) = stage_client::info(&spec, Duration::from_secs(5)).await.map_err(|e| (StatusCode::BAD_GATEWAY, e.message()))?;
        let (rtt, mbit) = measure_link(&spec).await.map_err(|e| (StatusCode::BAD_GATEWAY, e.message()))?;
        let h_threads = v["threads"].as_u64().unwrap_or(1) as usize;
        let h_tps = match r.tokens_per_s.filter(|x| x.is_finite() && *x > 0.0) {
            Some(x) => {
                speed_source = "given";
                x
            }
            None => estimate_tps(h_threads, total_bytes),
        };
        let free = v["ram_free_mb"].as_u64().unwrap_or_else(|| v["ram_total_mb"].as_u64().unwrap_or(0) / 2);
        // every hop goes through this computer: the link between the previous device and this one is the sum of the two legs
        let (prtt, pmbit) = prev.unwrap_or((0.0, 10_000.0));
        if let Some(last) = devs.last_mut() {
            last.link_to_next = Some(Link { rtt_ms: prtt + rtt, mbit: pmbit.min(mbit) });
        }
        prev = Some((rtt, mbit));
        devs.push(Device { name: h.name.clone(), ram_total_mb: v["ram_total_mb"].as_u64(), ram_free_mb: free, tokens_per_s: h_tps, prefill_tokens_per_s: None, link_to_next: None, holds_chat: false });
        shown.push(json!({ "device_id": h.device_id, "name": h.name, "ram_free_mb": free, "tokens_per_s": h_tps, "rtt_ms": (rtt * 10.0).round() / 10.0, "mbit": (mbit * 10.0).round() / 10.0 }));
        used.push(h);
    }
    let outcome = pipeplan::plan(&model.cost, ctx, &devs);
    #[cfg(test)]
    let outcome = even_split(outcome, model.n_layer, &devs);
    Ok(Planned { outcome, model, ctx, used, devices: shown, speed_source })
}

/// Tests: when set, a plan that fits on one computer is cut evenly over every computer given (a synthetic model is far smaller than the
/// fixed memory of one stage, so no memory number could make the planner split it). Never set in the program.
#[cfg(test)]
pub(crate) static FORCE_EVEN_SPLIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn even_split(o: Outcome, n_layer: usize, devs: &[Device]) -> Outcome {
    let Outcome::Plan(mut p) = o else { return o };
    if !FORCE_EVEN_SPLIT.load(std::sync::atomic::Ordering::SeqCst) || devs.len() < 2 || p.stages.is_empty() {
        return Outcome::Plan(p);
    }
    let t = p.stages[0].clone();
    let k = devs.len();
    let per = n_layer / k;
    p.stages = (0..k)
        .map(|i| pipeplan::StagePlan { device: i, name: devs[i].name.clone(), layer_start: i * per, layer_end: if i + 1 == k { n_layer } else { (i + 1) * per }, has_embedding: i == 0, has_head: i + 1 == k, ..t.clone() })
        .collect();
    p.left_out.clear();
    Outcome::Plan(p)
}

async fn measure_link(spec: &RemoteSpec) -> Result<(f64, f64), StageErr> {
    let mut rtts = Vec::new();
    for _ in 0..5 {
        rtts.push(stage_client::ping(spec, Duration::from_secs(4)).await?);
    }
    let mbit = stage_client::throughput(spec, Duration::from_secs(10)).await?;
    Ok((crate::linktest::median(&rtts), mbit.max(0.1)))
}

fn refusal_code(w: &Refusal) -> &'static str {
    match w {
        Refusal::InvalidInput => "err_pipe_invalid",
        Refusal::NoFit => "err_pipe_nofit",
        Refusal::Context => "err_pipe_context",
        Refusal::LinkTooSlow => "err_pipe_link",
        Refusal::TooSlow => "err_pipe_slow",
    }
}

/// The plan as JSON; `device_id` of each stage comes from the order of `used` (device 0 is this computer).
fn plan_json(p: &PipePlan, used: &[Helper]) -> Value {
    let id_of = |i: usize| if i == 0 { "self".to_string() } else { used.get(i - 1).map(|h| h.device_id.clone()).unwrap_or_default() };
    let r1 = |x: f64| (x * 10.0).round() / 10.0;
    json!({
        "ctx": p.ctx,
        "stages": p.stages.iter().map(|s| json!({
            "device_id": id_of(s.device), "name": s.name, "layer_start": s.layer_start, "layer_end": s.layer_end,
            "has_embedding": s.has_embedding, "has_head": s.has_head, "weights_mb": r1(s.weights_mb), "kv_mb": r1(s.kv_mb),
            "memory_mb": r1(s.memory_mb), "usable_mb": r1(s.usable_mb), "compute_ms_per_token": r1(s.compute_ms_per_token), "hop_in_ms": r1(s.hop_in_ms),
        })).collect::<Vec<_>>(),
        "left_out": p.left_out.iter().map(|i| id_of(*i)).collect::<Vec<_>>(),
        "decode_tps": (p.decode_tps * 100.0).round() / 100.0,
        "pipelined_tps": (p.pipelined_tps * 100.0).round() / 100.0,
        "prefill_link_tps": p.prefill_link_tps.map(r1),
        "prefill_tps": p.prefill_tps.map(r1),
        "no_speedup": true,
    })
}

fn outcome_json(pl: &Planned) -> Value {
    let model = json!({ "id": pl.model.id, "name": pl.model.name, "size": pl.model.size, "n_layer": pl.model.n_layer });
    match &pl.outcome {
        Outcome::Plan(p) => json!({ "ok": true, "plan": plan_json(p, &pl.used), "model": model, "devices": pl.devices, "speed_source": pl.speed_source }),
        Outcome::Refuse { why, message, max_ctx } => json!({
            "ok": false,
            "refusal": { "why": format!("{why:?}"), "code": refusal_code(why), "message": message, "max_ctx": max_ctx },
            "model": model, "devices": pl.devices, "speed_source": pl.speed_source,
        }),
    }
}

async fn plan(State(st): State<Shared>, headers: HeaderMap, Json(req): Json<PlanReq>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let pl = make_plan(&st, &req).await?;
    Ok(Json(outcome_json(&pl)))
}

// ------------------------------------------------------------------------------------------------ start, stop, status

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(req): Json<PlanReq>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    {
        let s = start_state();
        if s.state == "starting" {
            return Err((StatusCode::CONFLICT, coded("err_machines_busy", &[], "The machines are already starting. Wait for it to finish.")));
        }
    }
    if st.settings.read().await.engine_kind != "native" {
        return Err((StatusCode::CONFLICT, coded("err_machines_engine", &[], "Splitting a model across computers needs the built-in engine. Choose it in Settings first.")));
    }
    let pl = make_plan(&st, &req).await?;
    let Outcome::Plan(p) = &pl.outcome else { return Ok(Json(outcome_json(&pl))) };
    let plan_v = plan_json(p, &pl.used);
    // the targets, in plan order
    let mut targets = Vec::new();
    for s in &p.stages {
        let remote = if s.device == 0 { None } else { Some(pl.used[s.device - 1].spec()) };
        targets.push(Target { device_id: if s.device == 0 { "self".into() } else { pl.used[s.device - 1].device_id.clone() }, name: s.name.clone(), lo: s.layer_start, hi: s.layer_end, remote });
    }
    if targets.first().is_none_or(|t| t.remote.is_some()) {
        return Err((StatusCode::INTERNAL_SERVER_ERROR, coded("err_machines_plan", &[], "The plan does not start on this computer.")));
    }
    *start_state() = Starting { state: "starting", message: None, plan: Some(plan_v.clone()), model: Some(pl.model.id.clone()) };
    let args = BuildArgs {
        model_path: pl.model.path.clone(),
        model_id: pl.model.id.clone(),
        sha256: pl.model.sha256.clone(),
        ctx: pl.ctx as usize,
        q8: false,
        targets: targets.clone(),
        open_timeout: Duration::from_secs(900),
        call_timeout: Duration::from_secs(req.call_timeout_secs.unwrap_or(300).clamp(2, 3600)),
    };
    let (label, tps, ctx) = (pl.model.name.clone(), p.decode_tps, pl.ctx as usize);
    let st2 = st.clone();
    let model_id = pl.model.id.clone();
    let plan_v2 = plan_v.clone();
    tokio::spawn(async move {
        // the split that runs now and the model that runs now (if any) give their memory back first
        pipeline_run::stop_active().await;
        crate::resident::unload_all(&st2).await;
        st2.engines.native.stop().await;
        match pipeline_run::build(args).await {
            Ok((pipe, first)) => {
                let split = Split {
                    pipe: Mutex::new(pipe),
                    first,
                    model: label,
                    ctx,
                    stages: targets.iter().map(|t| StageInfo { device_id: t.device_id.clone(), name: t.name.clone(), lo: t.lo, hi: t.hi, remote: t.remote.clone() }).collect(),
                    plan: plan_v2.clone(),
                    tps_estimate: tps,
                    stats: Mutex::new(Stats::default()),
                    broken: Mutex::new(None),
                    cancel: std::sync::atomic::AtomicBool::new(false),
                };
                pipeline_run::set_active(Some(std::sync::Arc::new(split)));
                *start_state() = Starting { state: "ready", message: None, plan: Some(plan_v2), model: Some(model_id) };
            }
            Err(e) => {
                *start_state() = Starting { state: "error", message: Some(e.message()), plan: Some(plan_v2), model: Some(model_id) };
            }
        }
    });
    Ok(Json(json!({ "ok": true, "state": "starting", "plan": plan_v, "model": { "id": pl.model.id, "name": pl.model.name }, "speed_source": pl.speed_source })))
}

async fn stop(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let was = pipeline_run::stop_active().await;
    *start_state() = Starting { state: "stopped", message: None, plan: None, model: None };
    Ok(Json(json!({ "ok": true, "was_running": was })))
}

async fn status(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let s = start_state().clone();
    let active = pipeline_run::active();
    let mut health = Vec::new();
    let (mut tps_last, mut answers, mut state, mut message) = (Value::Null, 0u64, s.state.to_string(), s.message.clone().map(Value::String).unwrap_or(Value::Null));
    let mut tps_estimate = Value::Null;
    if let Some(a) = &active {
        let mut tasks = Vec::new();
        for si in a.stages.clone() {
            tasks.push(tokio::spawn(async move {
                let r = match &si.remote {
                    None => Ok(0.0),
                    Some(spec) => stage_client::ping(spec, Duration::from_secs(2)).await,
                };
                (si, r)
            }));
        }
        for t in tasks {
            let Ok((si, r)) = t.await else { continue };
            health.push(match r {
                Ok(rtt) => json!({ "device": si.device_id, "name": si.name, "ok": true, "rtt_ms": (rtt * 10.0).round() / 10.0 }),
                Err(e) => json!({ "device": si.device_id, "name": si.name, "ok": false, "rtt_ms": Value::Null, "error": e.message() }),
            });
        }
        let st = a.stats.lock().unwrap_or_else(|e| e.into_inner()).clone();
        tps_last = st.last_tokens_per_s.map(|v| json!((v * 100.0).round() / 100.0)).unwrap_or(Value::Null);
        answers = st.answers;
        tps_estimate = json!((a.tps_estimate * 100.0).round() / 100.0);
        if let Some(b) = a.broken() {
            state = "error".into();
            message = Value::String(b);
        } else {
            state = "ready".into();
        }
    }
    let plan = active.as_ref().map(|a| a.plan.clone()).or(s.plan.clone()).unwrap_or(Value::Null);
    if tps_estimate.is_null() {
        tps_estimate = plan["decode_tps"].clone();
    }
    Ok(Json(json!({
        "state": state, "message": message, "plan": plan, "model": s.model, "stage_health": health,
        "tps_estimate": tps_estimate, "tps_last": tps_last, "answers": answers,
    })))
}

#[cfg(test)]
#[path = "machines_api_tests.rs"]
mod tests;
