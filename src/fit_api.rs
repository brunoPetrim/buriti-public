//! The web side of the memory check (D132): `GET /api/fit?model=<catalog id or file name>&ctx=<n>` and the `fit` field of the catalog and
//! installed-model lists, all for the CURRENT settings (the query may override `engine`, `processor` and `gpu_layers` so that the form
//! can show the effect of a change before it is saved). The formulas are in `fit.rs`; this file only gathers the machine.

use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    catalog,
    config::Settings,
    errcode::coded,
    fit::{self, EngineKind, GpuPick, Machine, ModelSpec, Processor},
    server::{active, Shared},
};

/// What a verdict needs that does not depend on the model: measured once per request, then used for every model of a list.
pub struct FitContext {
    pub settings: Settings,
    pub engine: EngineKind,
    pub processor: Processor,
    pub ctx: u32,
    ram_total_mb: u64,
    ram_available_mb: Option<u64>,
    gpu: Option<GpuPick>,
}

#[derive(Default, Deserialize)]
pub struct Overrides {
    pub model: Option<String>,
    pub ctx: Option<u32>,
    pub engine: Option<String>,
    pub processor: Option<String>,
    pub gpu_layers: Option<u32>,
}

/// Measures the machine for the saved settings (with the overrides applied).
pub async fn context(st: &Shared, o: &Overrides) -> FitContext {
    // the engine that really serves (llama.cpp while the automatic fall back is in force, D203), not the saved kind; an `engine` override
    // below still wins (the form previews a change)
    let mut s = crate::fallback::effective(&st.engines, &*st.settings.read().await);
    if let Some(e) = o.engine.as_deref().filter(|e| ["native", "llama"].contains(e)) {
        s.engine_kind = e.to_string();
    }
    if let Some(p) = o.processor.as_deref().filter(|p| ["auto", "cpu", "gpu"].contains(p)) {
        s.processor = p.to_string();
    }
    if let Some(g) = o.gpu_layers {
        s.gpu_layers = g.min(999);
    }
    let ctx = o.ctx.unwrap_or(s.ctx_size).clamp(256, 4_194_304);
    // what the running engine holds is given back when the model is replaced, so it counts as available
    let eng = active(st).await;
    let running = matches!(eng.status().await.state, "ready" | "starting");
    let release_mb = if running {
        let mut pids = vec![sysinfo::Pid::from_u32(std::process::id())];
        pids.extend(eng.child_pid().await.map(sysinfo::Pid::from_u32));
        let mut sys = sysinfo::System::new();
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
        pids.iter().filter_map(|p| sys.process(*p)).map(|p| p.memory()).sum::<u64>() / 1_048_576
    } else {
        0
    };
    let (ram_total_mb, ram_available_mb) = fit::machine_ram(release_mb);
    // the adapter is looked up only when this setting can use one (the discovery spawns a child process the first time)
    let wants_gpu = if s.engine_kind == "native" { s.processor != "cpu" } else { s.gpu_layers > 0 };
    let gpu = if wants_gpu { fit::gpu_pick(&s.gpu_device).await } else { None };
    FitContext { engine: fit::engine_of(&s), processor: Processor::parse(&s.processor), settings: s, ctx, ram_total_mb, ram_available_mb, gpu }
}

impl FitContext {
    /// The loaded model stays: the RAM free now is what another model may take (`resident.rs`).
    pub(crate) fn keep_loaded(&mut self) {
        (self.ram_total_mb, self.ram_available_mb) = fit::machine_ram(0);
    }

    /// The machine as the verdict of `spec` sees it (what other parts of Buriti will take is reserved).
    pub(crate) fn machine(&self, spec: &ModelSpec, paths: &crate::config::Paths) -> Machine {
        Machine { ram_total_mb: self.ram_total_mb, ram_available_mb: self.ram_available_mb, gpu: self.gpu.clone(), reserved_mb: fit::reserved_mb(&self.settings, paths, spec, self.ctx) }
    }

    pub fn eval(&self, spec: &ModelSpec, paths: &crate::config::Paths) -> fit::FitResult {
        let m = self.machine(spec, paths);
        // the 8-bit KV cache (D198) belongs to the own engine; llama.cpp's plan stays f16
        let spec = if self.engine == EngineKind::Native { spec.clone().with_kv_type(&self.settings.kv_type) } else { spec.clone() };
        fit::fit(&spec, self.ctx, &m, self.engine, self.processor)
    }

    /// The verdict as JSON; when the numbers are for video memory it also names the adapter they apply to (`gpu`).
    fn json_of(&self, r: fit::FitResult) -> Value {
        let mut v = r.to_json();
        if r.memory == "vram" {
            if let (Some(o), Some(g)) = (v.as_object_mut(), &self.gpu) {
                o.insert("gpu".into(), g.name.clone().into());
            }
        }
        v
    }

    pub fn catalog_json(&self, e: &catalog::CatalogEntry, paths: &crate::config::Paths) -> Value {
        self.json_of(self.eval(&ModelSpec::of_catalog(e, &paths.models), paths))
    }

    pub fn file_json(&self, path: &std::path::Path, paths: &crate::config::Paths) -> Value {
        self.json_of(self.eval(&ModelSpec::of_file(path), paths))
    }
}

/// `GET /api/fit`: the verdict for one model, with the numbers behind it.
pub async fn handler(State(st): State<Shared>, Query(o): Query<Overrides>) -> Result<Json<Value>, (StatusCode, String)> {
    let name = o.model.clone().unwrap_or_default();
    if name.is_empty() {
        return Err((StatusCode::BAD_REQUEST, coded("err_fit_no_model", &[], "Say which model to check.")));
    }
    let fc = context(&st, &o).await;
    let paths = st.paths.clone();
    // a catalog id first, then a file of the models folder, then an absolute path to a .gguf (used where it is, as everywhere)
    let spec_and_label: Option<(ModelSpec, String)> = if let Some(e) = catalog::find(&name) {
        Some((ModelSpec::of_catalog(e, &paths.models), e.name.to_string()))
    } else if crate::config::valid_model_name(&name) && paths.models.join(&name).is_file() {
        Some((ModelSpec::of_file(&paths.models.join(&name)), name.clone()))
    } else {
        let p = std::path::PathBuf::from(&name);
        (p.is_absolute() && !crate::fsafe::is_non_local_spelling(&name) && crate::config::is_gguf(&p)).then(|| (ModelSpec::of_file(&p), name.clone()))
    };
    let Some((spec, label)) = spec_and_label else {
        return Err((StatusCode::NOT_FOUND, coded("err_fit_unknown_model", &[], "Model not found.")));
    };
    let mut v = fc.json_of(fc.eval(&spec, &paths));
    if let Some(m) = v.as_object_mut() {
        m.insert("model".into(), label.into());
        m.insert("ctx".into(), fc.ctx.into());
        m.insert("engine".into(), if fc.settings.engine_kind == "native" { "native" } else { "llama" }.into());
    }
    Ok(Json(v))
}

#[cfg(test)]
mod http_tests;
