//! "Join into one file" (ROADMAP 137): the job and the routes. A model of the models folder and one or more LoRA adapters become a new GGUF in
//! the same folder (`<model>-joined-<adapter>.gguf`), written by `quantize::join` in the child process of the trainer (`lora_child.rs`). The
//! files that go in are never changed.
//!
//! * `POST /api/lora/join/plan`    `{adapters: [{id | path, scale?}], base?, type?: same|Q8_0|F16, imatrix?}` -> what would be written: the name,
//!   the size, the free space, the formats, whether part of the change will be rounded away, and the licence of the base
//! * `POST /api/lora/join`         the same body -> `{output}`; one at a time, and not while another heavy job runs
//! * `GET  /api/lora/join/status`  state, phase, bytes done, the output and, at the end, how much of the change is in the file
//! * `POST /api/lora/join/cancel`  stops it; the partial file is deleted
//!
//! Owner only, like the rest of `/api/lora` (`lan.rs`). While a join runs the server counts as busy the same way as during a side-by-side
//! answer (`lora_job::begin_compare`), so nothing else heavy starts beside it.
//!
//! The base: without `base` it is the model the adapter was trained on, and the file must still be the SAME one (SHA-256 of the adapter's
//! record). With `base` the person chooses another file of the same model (joining into a bigger format than the one used for the training
//! keeps more of the change): the shapes must match, and a different file is said in the result.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    download::quantize_job::{human, margin, output_name_with},
    errcode::{coded, coded_owned},
    lora_job::{self, jerr, CompareGuard, JobErr, Trainer},
    lora_train_api::{fail, join_err_for, may_start, model_path, owner, slug, trainer},
    native::lora,
    quantize::join::{self, a70_join_plant, Piece, Plan, Report, Spec, Target},
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/lora/join/plan", post(plan)).route("/lora/join", post(start)).route("/lora/join/status", get(status)).route("/lora/join/cancel", post(cancel))
}

// ------------------------------------------------------------------------------------------------ the job

struct Inner {
    state: &'static str,
    phase: &'static str,
    done: u64,
    total: u64,
    error: Option<String>,
    report: Option<Report>,
    warnings: Vec<String>,
}

pub struct JoinJob {
    pub output: String,
    pub base: String,
    pub adapters: Vec<String>,
    cancel: AtomicBool,
    started: Instant,
    inner: Mutex<Inner>,
}

impl JoinJob {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn is_active(&self) -> bool {
        self.lock().state == "running"
    }

    pub fn status_json(&self) -> Value {
        let g = self.lock();
        let mut v = json!({
            "state": g.state, "phase": g.phase, "done": g.done, "total": g.total, "output": self.output, "base": self.base, "adapters": self.adapters,
            "elapsed_s": self.started.elapsed().as_secs(), "warnings": g.warnings,
        });
        if let Some(e) = &g.error {
            v["error"] = json!(e);
        }
        if let Some(r) = &g.report {
            v["kept"] = json!(r.kept);
            v["noise"] = json!(r.noise);
            v["output_bytes"] = json!(r.output_bytes);
            v["changed"] = json!(r.changed);
            v["copied"] = json!(r.copied);
        }
        v
    }

    fn finish(&self, state: &'static str, error: Option<String>) {
        let mut g = self.lock();
        g.state = state;
        g.error = error;
    }
}

fn jobs() -> &'static Mutex<HashMap<u16, Arc<JoinJob>>> {
    static J: OnceLock<Mutex<HashMap<u16, Arc<JoinJob>>>> = OnceLock::new();
    J.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn current(port: u16) -> Option<Arc<JoinJob>> {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).get(&port).cloned()
}

/// Is a join running on this server?
pub fn is_running(port: u16) -> bool {
    current(port).is_some_and(|j| j.is_active())
}

pub fn err_busy() -> JobErr {
    jerr(409, "err_lora_join_busy", vec![], "Adapters are being joined into a file. Wait until it ends, then try again.")
}

/// An adapter with a record: its name and the SHA-256 of the model it was trained on.
#[derive(Clone, Debug)]
struct Trained {
    label: String,
    base_sha: String,
}

/// Everything checked before the job starts.
pub struct Prepared {
    spec: Spec,
    plan: Plan,
    out_name: String,
    base_name: String,
    trained: Vec<Trained>,
    /// the person chose the base: another file than the one of the training is accepted, and said
    base_chosen: bool,
}

fn failed(e: &str) -> String {
    if crate::errcode::code_of(e).is_some() {
        e.to_string()
    } else {
        coded("err_lora_join_failed", &[e], format!("Joining failed: {e}"))
    }
}

fn run_thread(job: Arc<JoinJob>, trainer: Arc<dyn Trainer>, mut p: Prepared, guard: CompareGuard) {
    // the server stops being busy only after the end is written down
    let _guard = guard;
    crate::devpanel::log(format!("[lora] joining {} adapter(s) into one file", p.spec.adapters.len()));
    let Some(sha) = lora_job::sha256_file(&p.spec.base, &job.cancel) else {
        if job.cancel.load(Ordering::SeqCst) {
            job.finish("cancelled", None);
        } else {
            job.finish("failed", Some(failed("the model file could not be read")));
        }
        return;
    };
    for t in p.trained.iter().filter(|t| !t.base_sha.is_empty() && t.base_sha != sha && !a70_join_plant(9)) {
        if !p.base_chosen {
            job.finish(
                "failed",
                Some(coded("err_lora_join_base", &[&t.label, &p.base_name], format!("The adapter {} was trained on another version of {}: the file has changed since then.", t.label, p.base_name))),
            );
            return;
        }
        job.lock().warnings.push(coded("warn_lora_join_other_base", &[&t.label], format!("The adapter {} was trained on another file than the one it was joined to. Compare the answers before you use the result.", t.label)));
    }
    p.spec.base_sha256 = sha;
    job.lock().phase = "joining";
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        trainer.join(&p.spec, &job.cancel, &mut |done, total| {
            let mut g = job.lock();
            g.done = done;
            g.total = total;
        })
    }))
    .unwrap_or_else(|_| Err("the program stopped unexpectedly".into()));
    match r {
        Ok(rep) => {
            crate::devpanel::log("[lora] join done");
            let mut g = job.lock();
            g.done = g.total;
            g.warnings.extend(rep.warnings.iter().cloned());
            g.report = Some(rep);
            g.state = "done";
        }
        Err(e) => {
            // a child that died could not delete its own partial file
            let _ = std::fs::remove_file(crate::quantize::part_path(&p.spec.output));
            if job.cancel.load(Ordering::SeqCst) {
                job.finish("cancelled", None);
            } else {
                crate::devpanel::log("[lora] join failed");
                job.finish("failed", Some(failed(&e)));
            }
        }
    }
}

/// Starts the job (the caller holds the guard that makes the server busy).
pub fn launch(port: u16, trainer: Arc<dyn Trainer>, p: Prepared, guard: CompareGuard) -> Result<Arc<JoinJob>, JobErr> {
    let job = Arc::new(JoinJob {
        output: p.out_name.clone(),
        base: p.base_name.clone(),
        adapters: p.spec.adapters.iter().map(|a| a.label.clone()).collect(),
        cancel: AtomicBool::new(false),
        started: Instant::now(),
        inner: Mutex::new(Inner { state: "running", phase: "hashing", done: 0, total: p.plan.input_bytes, error: None, report: None, warnings: Vec::new() }),
    });
    jobs().lock().unwrap_or_else(|e| e.into_inner()).insert(port, job.clone());
    let j = job.clone();
    std::thread::Builder::new().name("lora-join".into()).spawn(move || run_thread(j, trainer, p, guard)).map_err(|e| {
        job.finish("failed", Some(failed(&e.to_string())));
        jerr(500, "err_lora_join_failed", vec![e.to_string()], format!("Joining failed: {e}"))
    })?;
    Ok(job)
}

/// Asks the join of this server to stop.
pub fn stop(port: u16) {
    if let Some(j) = current(port).filter(|j| j.is_active()) {
        j.cancel.store(true, Ordering::SeqCst);
    }
}

// ------------------------------------------------------------------------------------------------ the request

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct AdapterIn {
    /// an adapter of the list
    id: Option<String>,
    /// or a file of the person (GGUF or PEFT)
    path: Option<String>,
    scale: Option<f32>,
}

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
struct Body {
    adapters: Vec<AdapterIn>,
    base: Option<String>,
    #[serde(rename = "type")]
    target: Option<String>,
    imatrix: Option<String>,
}

fn refuse(e: String) -> ApiErr {
    let mut v: Value = serde_json::from_str(&failed(&e)).unwrap_or(Value::Null);
    v["error"] = v["en"].clone();
    (StatusCode::BAD_REQUEST, v.to_string())
}

fn filled(s: &Option<String>) -> Option<&str> {
    s.as_deref().map(|x| x.trim().trim_matches('"')).filter(|x| !x.is_empty())
}

/// Finds the files and checks the headers: what would be written. Blocking (it reads the adapters whole).
fn prepare(st: &Shared, b: &Body, threads: usize) -> Result<(Prepared, u64), ApiErr> {
    let home = &st.paths.home;
    let (mut pieces, mut trained, mut bases) = (Vec::new(), Vec::new(), Vec::<String>::new());
    for a in &b.adapters {
        let scale = a.scale.unwrap_or(1.0);
        if let Some(id) = filled(&a.id) {
            let path = lora_job::adapter_file(home, id).ok_or_else(|| fail(jerr(404, "err_lora_adapter_missing", vec![], "That adapter does not exist.")))?;
            let meta = lora_job::adapter_meta(home, id).unwrap_or(Value::Null);
            let label = meta["name"].as_str().filter(|n| !n.trim().is_empty()).unwrap_or(id).trim().to_string();
            trained.push(Trained { label: label.clone(), base_sha: meta["base_sha256"].as_str().unwrap_or("").to_string() });
            if let Some(n) = meta["base_name"].as_str().filter(|n| !bases.iter().any(|x| x == n)) {
                bases.push(n.to_string());
            }
            pieces.push(Piece { path, scale, label });
        } else {
            let p = filled(&a.path).unwrap_or("");
            if !lora::valid_path(p) {
                return Err(refuse(coded("err_lora_path", &[], "Invalid adapter path: use the full path of a .gguf or .safetensors file.")));
            }
            let path = PathBuf::from(p);
            let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            // a PEFT adapter is always called adapter_model: its folder has the name
            let label = if stem == "adapter_model" { path.parent().and_then(Path::file_name).map(|s| s.to_string_lossy().into_owned()).unwrap_or(stem) } else { stem };
            pieces.push(Piece { path, scale, label });
        }
    }
    if pieces.is_empty() {
        return Err(refuse(coded("err_lora_join_none", &[], "Choose at least one adapter to join.")));
    }
    let base_chosen = filled(&b.base).is_some();
    let base_name = match (filled(&b.base), bases.as_slice()) {
        (Some(n), _) => n.to_string(),
        (None, [one]) => one.clone(),
        _ => return Err(refuse(coded("err_lora_join_base_choose", &[], "Choose the model to join the adapters to: they were trained on different models, or do not say which."))),
    };
    let base = model_path(st, &base_name).map_err(fail)?;
    let target = Target::parse(b.target.as_deref().unwrap_or("")).map_err(refuse)?;
    let imatrix_name = filled(&b.imatrix).unwrap_or("").to_string();
    let imatrix = if imatrix_name.is_empty() { None } else { Some(crate::imatrix::path_of(&st.paths, &imatrix_name).map_err(refuse)?) };
    let stem = base_name.strip_suffix(".gguf").unwrap_or(&base_name).to_string();
    let mut suffix = format!("joined-{}", slug(&pieces[0].label));
    if pieces.len() > 1 {
        suffix.push_str(&format!("-and-{}-more", pieces.len() - 1));
    }
    if target != Target::Same {
        suffix.push_str(&format!("-{}", target.name()));
    }
    let out_name = output_name_with(&st.paths.models, &stem, &suffix);
    // the hash is worked out by the job: a text of the same length keeps the size of the plan exact
    let spec = Spec { base, adapters: pieces, output: st.paths.models.join(&out_name), target, imatrix, imatrix_name, base_sha256: "0".repeat(64), threads, slab_elems: 0 };
    let plan = join::plan(&spec).map_err(refuse)?;
    let need = plan.output_bytes + margin(plan.output_bytes);

    Ok((Prepared { spec, plan, out_name, base_name, trained, base_chosen }, need))
}

/// The licence of the base: what its file says, and its id in the catalog (the page shows the limits of a catalog licence).
fn licence_of(base: &Path, name: &str) -> Value {
    let g = lora::open_base(base).ok();
    let text = |k: &str| g.as_ref().and_then(|g| g.meta.get(k)).and_then(crate::native::gguf::Value::as_str).map(str::to_string);
    let entry = crate::catalog::CATALOG.iter().find(|e| e.file == name);
    json!({
        "license": entry.map(|e| e.license.to_string()).or_else(|| text("general.license.name")).or_else(|| text("general.license")),
        "link": text("general.license.link"),
        "catalog_id": entry.map(|e| e.id),
    })
}

async fn prepared(st: &Shared, b: Body) -> Result<(Prepared, u64, Option<u64>), ApiErr> {
    let threads = st.settings.read().await.threads as usize;
    let st2 = st.clone();
    tokio::task::spawn_blocking(move || {
        let free = (st2.downloads.free_space_fn())(&st2.paths.models);
        prepare(&st2, &b, threads).map(|(p, need)| (p, need, free))
    })
    .await
    .map_err(|e| join_err_for("join", e))?
}

// ------------------------------------------------------------------------------------------------ the routes

/// The owner check of the trainer routes (planted 12: a device of the network can join).
fn mine(headers: &HeaderMap) -> Result<(), ApiErr> {
    if a70_join_plant(12) {
        return Ok(());
    }
    owner(headers)
}

async fn plan(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Body>) -> Result<Json<Value>, ApiErr> {
    mine(&headers)?;
    let (p, need, free) = prepared(&st, b).await?;
    let (path, name) = (p.spec.base.clone(), p.base_name.clone());
    let licence = tokio::task::spawn_blocking(move || licence_of(&path, &name)).await.map_err(|e| join_err_for("join", e))?;
    let mut v = serde_json::to_value(&p.plan).unwrap_or(Value::Null);
    v["output"] = json!(p.out_name);
    v["base"] = json!(p.base_name);
    v["type"] = json!(p.spec.target.name());
    v["need_bytes"] = json!(need);
    v["free_bytes"] = json!(free);
    v["fits"] = json!(free.is_none_or(|f| f >= need));
    v["licence"] = licence;
    Ok(Json(v))
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Body>) -> Result<Json<Value>, ApiErr> {
    mine(&headers)?;
    let free_to_go = |st: &Shared| -> Result<(), ApiErr> {
        may_start(st).map_err(fail)?;
        // a conversion, a quantization or an importance matrix also uses the disk and the processor
        if st.downloads.imatrix_blocked() {
            return Err(fail(jerr(409, "err_lora_busy_other", vec![], "The computer is busy with a chat answer, a picture, a video or a comparison. Wait until it ends, then try again.")));
        }
        Ok(())
    };
    if !a70_join_plant(10) {
        free_to_go(&st)?;
    }
    let (p, need, free) = prepared(&st, b).await?;
    if let Some(f) = free.filter(|f| *f < need) {
        return Err(refuse(coded_owned("err_quant_no_space", vec![human(need), human(f)], format!("Not enough free disk space: {} needed, {} free.", human(need), human(f)))));
    }
    // `begin_compare` refuses a second heavy job of the trainer, also one that started while this request was checking
    let guard = lora_job::begin_compare(st.port).map_err(|e| fail(if is_running(st.port) { err_busy() } else { e }))?;
    let j = launch(st.port, trainer(&st), p, guard).map_err(fail)?;
    Ok(Json(json!({ "ok": true, "output": j.output })))
}

async fn status(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    mine(&headers)?;
    Ok(Json(current(st.port).map(|j| j.status_json()).unwrap_or_else(|| json!({ "state": "idle" }))))
}

async fn cancel(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    mine(&headers)?;
    stop(st.port);
    Ok(Json(json!({ "ok": true })))
}

#[cfg(test)]
#[path = "lora_join_tests.rs"]
mod tests;
