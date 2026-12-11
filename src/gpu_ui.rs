//! What the Settings screen shows about the GPUs (task mC): the adapter list with each one's memory, and the "test this GPU" route.
//!
//! The adapter data comes from the isolated discovery (`gpu::discover_isolated`) and the memory from `nvidia-smi` through `gpu::merge`; the
//! "does the model fit" figures stay in `fit.rs`. The test opens the adapter in a CHILD process (the same `probe_isolated` the engine uses before
//! it loads a model, D64/D69), so a driver that crashes cannot take the server down. It never runs while a model is loaded or loading: the engine
//! may hold the same GPU, and two users of a 2 GB card is exactly the case that must not happen silently.

use axum::{extract::State, http::StatusCode, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{
    errcode::coded,
    server::{active, Shared},
};

/// The adapters as JSON for `/api/system`: everything the discovery reports plus `vram_mb` (null when unknown).
pub fn adapters_json(adapters: &[crate::gpu::discovery::AdapterReport], infos: &[crate::gpu::GpuInfo]) -> Value {
    Value::Array(
        adapters
            .iter()
            .map(|a| {
                let mut v = serde_json::to_value(a).unwrap_or(Value::Null);
                let vram = infos.iter().find(|g| crate::gpu::same_gpu(&g.name, &a.name)).and_then(|g| g.vram_mb);
                if let Some(o) = v.as_object_mut() {
                    o.insert("vram_mb".into(), vram.map_or(Value::Null, Value::from));
                }
                v
            })
            .collect(),
    )
}

#[derive(Deserialize)]
pub struct TestBody {
    #[serde(default)]
    pub device: String,
}

static TESTING: AtomicBool = AtomicBool::new(false);

/// Why a test must not start now, or `None` when it may.
pub fn refusal(engine_state: &str, software: bool, already_testing: bool) -> Option<(&'static str, &'static str)> {
    if matches!(engine_state, "ready" | "starting" | "sleeping") {
        Some(("err_gpu_test_busy", "Stop the model first: it may be using the GPU, and the test would share it."))
    } else if software {
        Some(("err_gpu_test_software", "That is a software renderer, not a real GPU; it is never used as the GPU."))
    } else if already_testing {
        Some(("err_gpu_test_running", "A GPU test is already running."))
    } else {
        None
    }
}

/// `POST /api/gpu/test` with `{ "device": "<gpu_device setting>" }`: opens the adapter the setting selects (in a child process, 30 s limit) and
/// runs the engine's own health check on it. Answers `{ ok, adapter, backend, error }`.
pub async fn test_handler(State(st): State<Shared>, Json(b): Json<TestBody>) -> Result<Json<Value>, (StatusCode, String)> {
    use crate::gpu::select::{select_adapter, AdapterSelector};
    let d = crate::gpu::discover_isolated().await;
    let device = if b.device.trim().is_empty() { "best" } else { b.device.trim() };
    let picked = select_adapter(&d.adapters, &AdapterSelector::parse(device));
    let state = active(&st).await.status().await.state;
    let software = picked.as_ref().ok().is_some_and(|&i| d.adapters[i].software);
    if let Some((code, en)) = refusal(state, software, TESTING.load(Ordering::SeqCst)) {
        return Err((StatusCode::CONFLICT, coded(code, &[], en)));
    }
    let Ok(index) = picked else {
        return Err((StatusCode::NOT_FOUND, coded("err_gpu_test_none", &[], "No GPU was found for this choice.")));
    };
    if TESTING.swap(true, Ordering::SeqCst) {
        return Err((StatusCode::CONFLICT, coded("err_gpu_test_running", &[], "A GPU test is already running.")));
    }
    let name = d.adapters[index].name.clone();
    let backend = d.adapters[index].backend.clone();
    let r = crate::gpu::probe_isolated(&index.to_string(), std::time::Duration::from_secs(30)).await;
    TESTING.store(false, Ordering::SeqCst);
    Ok(Json(match r {
        Ok(p) => json!({ "ok": true, "adapter": p.adapter, "backend": p.backend }),
        Err(e) => json!({ "ok": false, "adapter": name, "backend": backend, "error": e }),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_test_never_runs_over_a_loaded_model_or_a_software_renderer() {
        for s in ["ready", "starting", "sleeping"] {
            assert_eq!(refusal(s, false, false).map(|r| r.0), Some("err_gpu_test_busy"), "{s}");
        }
        assert_eq!(refusal("stopped", true, false).map(|r| r.0), Some("err_gpu_test_software"));
        assert_eq!(refusal("stopped", false, true).map(|r| r.0), Some("err_gpu_test_running"));
        assert_eq!(refusal("stopped", false, false), None);
        assert_eq!(refusal("error", false, false), None);
    }

    #[test]
    fn adapters_get_their_memory_by_name() {
        use crate::gpu::discovery::*;
        let a = |name: &str, backend: &str| AdapterReport {
            name: name.into(),
            vendor_id: 0,
            vendor: "x".into(),
            device_id: 0,
            device_type: "discrete".into(),
            backend: backend.into(),
            driver: String::new(),
            driver_info: String::new(),
            software: false,
            limits: LimitsReport {
                max_buffer_size: 1,
                max_storage_buffer_binding_size: 1,
                max_compute_workgroup_size_x: 1,
                max_compute_workgroup_size_y: 1,
                max_compute_workgroup_size_z: 1,
                max_compute_invocations_per_workgroup: 1,
                max_compute_workgroups_per_dimension: 1,
                max_compute_workgroup_storage_size: 1,
                min_subgroup_size: 0,
                max_subgroup_size: 0,
            },
            features: FeaturesReport { shader_f16: false, subgroup: false },
        };
        let infos = vec![crate::gpu::GpuInfo { name: "NVIDIA GeForce 940MX".into(), vram_mb: Some(2048), hint: "CUDA / Vulkan".into() }];
        let v = adapters_json(&[a("NVIDIA GeForce 940MX", "Vulkan"), a("Intel(R) HD Graphics 620", "Vulkan")], &infos);
        assert_eq!(v[0]["vram_mb"], 2048);
        assert!(v[1]["vram_mb"].is_null(), "an unknown memory is null, never a guess");
        assert_eq!(v[0]["backend"], "Vulkan");
    }
}
