//! Several chat models resident at once (ROADMAP item 17), opt-in with the `resident_models` setting; the default (1) never gets
//! here and keeps the legacy single slot (`v1_swap`).
//!
//! The model of the settings stays in the engines of `AppState` (the "primary": the one the app's own screens use). A `/v1` request
//! that names another installed model gets an EXTRA engine of this pool, next to the primary, when [`crate::residency::plan`]
//! says it fits; otherwise the legacy swap runs (which drops every extra first). The primary is never evicted by an extra.
//!
//! Locking: an extra is loaded only while the caller holds the exclusive side of the `v1_swap` gate; every request holds a shared
//! lease on the gate and, on an extra, a [`SlotLease`] (the per-slot busy state). Stopping the engine in the app, saving settings,
//! deleting a model, training or the self test drop the extras without the gate: they bump the generation so that a load in
//! progress is thrown away.
//!
//! Limits (deliberate): the primary on the GPU means one model only (D229); an extra always computes on the CPU; MLX folders are
//! never extras; an extra starts with no autocomplete model, no draft model and one parallel slot.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst},
        Arc, Mutex, MutexGuard, OnceLock,
    },
    time::Duration,
};

use crate::{
    config::{Paths, Settings},
    engine::Engine,
    fit::{ModelSpec, Verdict},
    residency::{self, Budget, Plan, Slot, Want},
    server::Shared,
    v1_swap::{SwapErr, Target},
};

/// Same bound as the legacy swap: a load still "starting" after this long is given up.
const LOAD_LIMIT: Duration = Duration::from_secs(15 * 60);

/// Planted bugs of this round (`BURITI_PLANT_A27_RESIDENT=<n>`, test builds only). See the tests for the list.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_RESIDENT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

struct Extra {
    model: String,
    engine: Arc<dyn Engine>,
    /// the settings it was started with: a change of settings makes it stale
    key: String,
    mb: u64,
    last_used: u64,
    /// requests holding it now
    leases: Arc<AtomicUsize>,
    /// number of the llama-server log file
    log: usize,
}

impl Extra {
    fn busy(&self) -> bool {
        self.leases.load(SeqCst) > 0 || self.engine.keep_info().is_some_and(|k| k.busy)
    }
}

#[derive(Default)]
struct Pool {
    slots: Vec<Extra>,
    /// bumped by `unload_all`
    generation: u64,
    /// the model an extra engine is loading now
    loading: Option<String>,
}

static CLOCK: AtomicU64 = AtomicU64::new(1);

fn tick() -> u64 {
    CLOCK.fetch_add(1, SeqCst)
}

/// One pool per data folder (the process has one; the tests of this crate each have their own).
fn pool(home: &Path) -> Arc<Mutex<Pool>> {
    static POOLS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<Pool>>>>> = OnceLock::new();
    let mut all = POOLS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    all.entry(home.to_path_buf()).or_default().clone()
}

fn lock(p: &Mutex<Pool>) -> MutexGuard<'_, Pool> {
    p.lock().unwrap_or_else(|e| e.into_inner())
}

/// A request's hold on an extra model: it makes the slot busy and names the engine to answer with.
pub struct SlotLease {
    pub engine: Arc<dyn Engine>,
    pub model: String,
    leases: Arc<AtomicUsize>,
}

impl SlotLease {
    fn take(x: &mut Extra) -> SlotLease {
        x.last_used = tick();
        x.leases.fetch_add(1, SeqCst);
        SlotLease { engine: x.engine.clone(), model: x.model.clone(), leases: x.leases.clone() }
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if !plant(1) {
            self.leases.fetch_sub(1, SeqCst);
        }
    }
}

/// The settings an extra engine starts with: the saved ones with the model replaced and everything that would take memory outside
/// the plan (GPU, parallel slots, autocomplete model, draft model) switched off.
fn extra_settings(cur: &Settings, model: &str) -> Settings {
    let mut s = cur.clone();
    (s.model, s.model_path) = (model.to_string(), String::new());
    s.processor = "cpu".into();
    s.gpu_layers = 0;
    s.parallel = "1".into();
    s.fim_mode = "off".into();
    s.draft_model = String::new();
    s.speculative = "off".into();
    s
}

fn key_of(s: &Settings) -> String {
    let mut s = s.clone();
    // what only the screens use does not reload a model
    s.ui_lang = String::new();
    s.autostart = false;
    s.resident_models = 0;
    s.idle_models = Default::default();
    serde_json::to_string(&s).unwrap_or_default()
}

// ------------------------------------------------------------------------------------------ test hooks

/// What the tests give instead of the real machine and the real engines.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestEnv {
    /// creates the engine of an extra
    pub factory: Arc<dyn Fn() -> Arc<dyn Engine> + Send + Sync>,
    /// MB each model needs (a model not listed cannot be judged)
    pub need: HashMap<String, u64>,
    pub ram_total_mb: u64,
    pub ram_available_mb: Option<u64>,
    /// the model of the settings is on the GPU
    pub gpu: bool,
}

#[cfg(test)]
pub(crate) fn test_envs() -> &'static Mutex<HashMap<PathBuf, TestEnv>> {
    static E: OnceLock<Mutex<HashMap<PathBuf, TestEnv>>> = OnceLock::new();
    E.get_or_init(Default::default)
}

#[cfg(test)]
fn test_env(paths: &Paths) -> Option<TestEnv> {
    test_envs().lock().unwrap_or_else(|e| e.into_inner()).get(&paths.home).cloned()
}

fn new_engine(paths: &Paths, kind: &str, s: &Settings, log: usize) -> Arc<dyn Engine> {
    #[cfg(test)]
    if let Some(t) = test_env(paths) {
        return (t.factory)();
    }
    let inner: Arc<dyn Engine> = if kind == "native" {
        Arc::new(crate::native::NativeEngine::new(paths.clone()))
    } else {
        Arc::new(crate::engine::llama_server::LlamaServerEngine::new(paths.clone(), s.engine_port).with_log(format!("engine-resident-{log}.log")))
    };
    Arc::new(crate::idle::IdleEngine::new(inner, paths.clone()))
}

// ------------------------------------------------------------------------------------------ memory

struct Need {
    primary_mb: u64,
    want_mb: u64,
    budget: Budget,
}

/// The memory picture for keeping the primary and loading `model`, or `None` when it cannot be judged (the legacy swap decides).
async fn measure(st: &Shared, cur: &Settings, model: &str, path: &Path) -> Option<Need> {
    let max = residency::clamp_max(cur.resident_models as usize);
    #[cfg(test)]
    if let Some(t) = test_env(&st.paths) {
        if t.gpu && !plant(2) {
            return None;
        }
        let primary_mb = *t.need.get(&crate::openai::model_id(cur))?;
        let want_mb = *t.need.get(model)?;
        return Some(Need { primary_mb, want_mb, budget: Budget { ram_total_mb: t.ram_total_mb, ram_available_mb: t.ram_available_mb, max_resident: max } });
    }
    let _ = model;
    let eff = crate::fallback::effective(&st.engines, cur);
    let mut fc = crate::fit_api::context(st, &Default::default()).await;
    fc.keep_loaded();
    let primary_path = cur.model_file(&st.paths).ok()?;
    let rp = fc.eval(&ModelSpec::of_file(&primary_path), &st.paths);
    // the primary on the GPU: one model per process (D229)
    let on_gpu = if eff.engine_kind == "native" { eff.processor == "gpu" || (eff.processor == "auto" && rp.memory == "vram") } else { eff.gpu_layers > 0 };
    if on_gpu {
        return None;
    }
    let extra = extra_settings(cur, &path.file_name()?.to_string_lossy());
    let kind = crate::fallback::planned_kind(&st.paths, &extra);
    let o = crate::fit_api::Overrides { engine: Some(kind), processor: Some("cpu".into()), gpu_layers: Some(0), ..Default::default() };
    let mut fx = crate::fit_api::context(st, &o).await;
    fx.keep_loaded();
    let rt = fx.eval(&ModelSpec::of_file(path), &st.paths);
    if rp.needed_mb == 0 || rt.needed_mb == 0 || rp.verdict == Verdict::Unknown || rt.verdict == Verdict::Unknown {
        return None;
    }
    let lora = crate::parallel::lora_reserve_mb(&eff);
    let primary_mb = rp.needed_mb + crate::parallel::fim_reserve_mb(&eff, &st.paths) + crate::parallel::draft_reserve_mb(&eff) + lora;
    let (ram_total_mb, ram_available_mb) = crate::fit::machine_ram(0);
    Some(Need { primary_mb, want_mb: rt.needed_mb + lora, budget: Budget { ram_total_mb, ram_available_mb, max_resident: max } })
}

// ------------------------------------------------------------------------------------------ hit / load

fn alive(state: &str) -> bool {
    matches!(state, "ready" | "sleeping")
}

/// The extra that already holds the target, loaded with the current settings.
pub async fn hit(st: &Shared, cur: &Settings, target: &Target) -> Option<SlotLease> {
    if cur.resident_models <= 1 || target.mlx {
        return None;
    }
    let key = key_of(&extra_settings(cur, &target.model));
    let p = pool(&st.paths.home);
    let lease = lock(&p).slots.iter_mut().find(|x| x.model == target.model && (x.key == key || plant(3))).map(SlotLease::take)?;
    alive(lease.engine.status().await.state).then_some(lease)
}

/// Stops and forgets the extras that went to sleep, died or were loaded with other settings. Only under the exclusive gate.
async fn prune(st: &Shared, cur: &Settings) {
    let p = pool(&st.paths.home);
    let all: Vec<(String, String, Arc<dyn Engine>)> = lock(&p).slots.iter().map(|x| (x.model.clone(), x.key.clone(), x.engine.clone())).collect();
    for (model, key, engine) in all {
        if engine.status().await.state == "ready" && (key == key_of(&extra_settings(cur, &model)) || plant(3)) {
            continue;
        }
        lock(&p).slots.retain(|x| !Arc::ptr_eq(&x.engine, &engine));
        engine.stop().await;
    }
}

async fn start_and_wait(engine: &Arc<dyn Engine>, s: &Settings) -> Result<(), String> {
    engine.start(s).await?;
    let t0 = std::time::Instant::now();
    loop {
        let status = engine.status().await;
        match status.state {
            "starting" if t0.elapsed() < LOAD_LIMIT => tokio::time::sleep(Duration::from_millis(50)).await,
            "ready" | "sleeping" => return Ok(()),
            "starting" => return Err("the model took too long to load".into()),
            _ => return Err(status.message.unwrap_or_else(|| format!("engine state: {}", status.state))),
        }
    }
}

/// Loads `target` next to the primary. `Ok(None)` = several models are not possible here: the legacy swap decides. The caller
/// holds the exclusive side of the `v1_swap` gate.
pub async fn load(st: &Shared, cur: &Settings, target: &Target) -> Result<Option<SlotLease>, SwapErr> {
    if cur.resident_models <= 1 || target.mlx || !cur.has_model() {
        return Ok(None);
    }
    let primary = st.engines.get(&crate::fallback::active_kind(&st.engines, &cur.engine_kind, cur));
    if !alive(primary.status().await.state) {
        return Ok(None);
    }
    prune(st, cur).await;
    if let Some(l) = hit(st, cur, target).await {
        return Ok(Some(l));
    }
    let p = pool(&st.paths.home);
    let generation = lock(&p).generation;
    // measured after the prune: the free RAM now misses every model that stays
    let Some(need) = measure(st, cur, &target.model, &target.path).await else { return Ok(None) };
    let primary_busy = primary.keep_info().is_some_and(|k| k.busy);
    let mut slots = vec![Slot { id: crate::openai::model_id(cur), mb: need.primary_mb, busy: primary_busy, pinned: true, last_used: u64::MAX }];
    slots.extend(lock(&p).slots.iter().map(|x| Slot {
        id: x.model.clone(),
        mb: x.mb,
        busy: x.busy(),
        pinned: x.engine.keep_info().is_some_and(|k| k.forever && k.from_request),
        last_used: x.last_used,
    }));
    let want = Want { id: target.model.clone(), mb: need.want_mb };
    let unload = match residency::plan(&slots, &want, &need.budget) {
        Plan::Load { unload } => unload,
        Plan::Hit => return Ok(None),
        Plan::Refuse { .. } if plant(4) => vec![],
        Plan::Refuse { .. } => return Ok(None),
    };
    // the primary never leaves through this path
    if unload.contains(&crate::openai::model_id(cur)) {
        return Ok(None);
    }
    for id in unload {
        let victim = {
            let mut g = lock(&p);
            g.slots.iter().position(|x| x.model == id).map(|i| g.slots.remove(i))
        };
        if let Some(v) = victim {
            if !plant(5) {
                v.engine.stop().await;
            }
        }
    }
    let s = extra_settings(cur, &target.model).sanitize().map_err(SwapErr::Load)?;
    let kind = crate::fallback::planned_kind(&st.paths, &s);
    let log = {
        let mut g = lock(&p);
        g.loading = Some(target.model.clone());
        (1..).find(|n| g.slots.iter().all(|x| x.log != *n)).unwrap_or(1)
    };
    let engine = new_engine(&st.paths, &kind, &s, log);
    let loaded = start_and_wait(&engine, &s).await;
    lock(&p).loading = None;
    if let Err(e) = loaded {
        engine.stop().await;
        // the built-in engine refused it: the legacy swap knows how to fall back to llama.cpp
        return if kind == "native" && st.paths.engine_binary().is_file() { Ok(None) } else { Err(SwapErr::Load(e)) };
    }
    let lease = {
        let mut g = lock(&p);
        (g.generation == generation || plant(6)).then(|| {
            let mut x = Extra { model: target.model.clone(), engine: engine.clone(), key: key_of(&extra_settings(cur, &target.model)), mb: need.want_mb, last_used: 0, leases: Arc::default(), log };
            let lease = SlotLease::take(&mut x);
            g.slots.push(x);
            lease
        })
    };
    if lease.is_none() {
        // the user stopped the engine or changed the settings while it loaded
        engine.stop().await;
    }
    Ok(lease)
}

// ------------------------------------------------------------------------------------------ the rest of the program

/// Drops every extra (stop of the engine, settings saved, legacy swap, training, self test, shutdown).
pub async fn unload_all(st: &Shared) {
    let p = pool(&st.paths.home);
    let drained: Vec<Extra> = {
        let mut g = lock(&p);
        g.generation += 1;
        if plant(7) {
            Vec::new()
        } else {
            g.slots.drain(..).collect()
        }
    };
    for x in drained {
        x.engine.stop().await;
    }
}

/// Before model files are deleted: unloads the extras that hold one of `names`. `false` = one of them is in use, nothing changed.
pub async fn release(st: &Shared, names: &[String]) -> bool {
    let p = pool(&st.paths.home);
    let named = |m: &str| names.iter().any(|n| n.eq_ignore_ascii_case(m));
    let drained: Vec<Extra> = {
        let mut g = lock(&p);
        if g.loading.as_deref().is_some_and(named) || (g.slots.iter().any(|x| named(&x.model) && x.busy()) && !plant(8)) {
            return false;
        }
        let (out, keep): (Vec<Extra>, Vec<Extra>) = g.slots.drain(..).partition(|x| named(&x.model));
        g.slots = keep;
        out
    };
    for x in drained {
        x.engine.stop().await;
    }
    true
}

/// Planned memory of the extras, in MB (what unloading them would give back).
pub fn held_mb(st: &Shared) -> u64 {
    let p = pool(&st.paths.home);
    let total = lock(&p).slots.iter().map(|x| x.mb).sum();
    total
}

/// One extra model in memory, for the loaded-models lists.
pub struct Loaded {
    pub model: String,
    pub engine: &'static str,
    pub mb: u64,
    pub info: Option<crate::idle::KeepInfo>,
}

/// The extras that are in memory now (one unloaded for being idle is not).
pub async fn loaded(st: &Shared) -> Vec<Loaded> {
    let p = pool(&st.paths.home);
    let all: Vec<(String, u64, Arc<dyn Engine>)> = lock(&p).slots.iter().map(|x| (x.model.clone(), x.mb, x.engine.clone())).collect();
    let mut out = Vec::new();
    for (model, mb, engine) in all {
        if engine.status().await.state == "ready" {
            out.push(Loaded { model, engine: engine.name(), mb, info: engine.keep_info() });
        }
    }
    out
}

#[cfg(test)]
#[path = "resident_tests.rs"]
mod tests;
