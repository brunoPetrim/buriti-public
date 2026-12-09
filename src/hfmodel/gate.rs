//! The macOS gate of the MLX feature (task T6). One function decides; the product entry points call the `check_*` ones.
//! Everything under `hfmodel/` compiles and is tested on every platform; `Model::load(folder)` does NOT check the gate
//! (the tests load synthetic folders on Windows). Catalog and listing endpoints are data only and work everywhere.
//!
//! Safetensors tab (m6, 2026-12-08): FLOAT folders (no `quantization` section in config.json and only F32/F16/BF16 tensors,
//! both read from the folder, never from its name) are allowed on every platform; MLX-quantized folders stay macOS-only.

use std::path::Path;

use crate::config::{Paths, Settings};
use crate::errcode::coded;

/// Pure rule: macOS, or the test switch `BURITI_TEST_MLX=1` (owner decision: an env var in all builds, because the
/// integration tests under `tests/` are built without `cfg(test)`; it is not editable from the web).
pub fn mlx_supported_with(env: Option<&str>) -> bool {
    cfg!(target_os = "macos") || env == Some("1")
}

/// Real. Reads the environment on every call (cheap; lets tests toggle it) instead of once per process.
pub fn mlx_supported() -> bool {
    mlx_supported_with(std::env::var("BURITI_TEST_MLX").ok().as_deref())
}

/// Is the folder a plain FLOAT Hugging Face model? Judged from the folder itself: `config.json` parses and has no
/// `quantization` / `quantization_config` section, and every tensor of every shard header is F32, F16 or BF16 (a U32/U8/other
/// tensor, which is how MLX stores packed weights, makes it not float). Reads headers only (no weight byte); never panics:
/// anything unreadable is "not float" (the caller then keeps the macOS-only answer).
pub fn folder_is_float(dir: &Path) -> bool {
    use super::safetensors::{StDir, StDtype};
    #[cfg(test)]
    let plant = PLANT.with(|p| p.get());
    #[cfg(not(test))]
    let plant = 0u8;
    if plant == 1 {
        return true;
    }
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else { return false };
    if bytes.len() > 16 << 20 {
        return false;
    }
    let Ok(cfg) = serde_json::from_slice::<serde_json::Value>(super::folder::strip_bom(&bytes)) else { return false };
    if !cfg.is_object() || (plant != 3 && (cfg.get("quantization").is_some() || cfg.get("quantization_config").is_some())) {
        return false;
    }
    let Ok(st) = StDir::open(dir) else { return false };
    let mut any = false;
    for n in st.names() {
        any = true;
        if plant != 2 && !st.get(n).is_some_and(|t| matches!(t.dtype, StDtype::F32 | StDtype::F16 | StDtype::BF16)) {
            return false;
        }
    }
    any
}

/// May this system use the folder? macOS: any supported folder; elsewhere (or without the test switch): float folders only.
pub fn folder_allowed(dir: &Path) -> bool {
    mlx_supported() || folder_is_float(dir)
}

/// The folder a settings value selects, when it can be found (`None` for a name or path that does not resolve).
fn selected_dir(s: &Settings, paths: &Paths) -> Option<std::path::PathBuf> {
    crate::hfmodel::folder::resolve(paths, s).ok()
}

/// `Some("err_mlx_platform")` when MLX actions are refused on this system, else `None` (for `/api/system` and the catalog).
pub fn reason_code() -> Option<&'static str> {
    (!mlx_supported()).then_some("err_mlx_platform")
}

/// Does `s` select a folder model? `folder::selects_folder` (the rule of the folder module), plus the plain syntax of the
/// selection itself (`mlx/<id>` as the name, or an existing directory as the path), so the gate refuses even while the folder
/// rules are not complete: a platform that cannot run MLX never accepts such a selection.
fn selects_mlx(s: &Settings) -> bool {
    crate::hfmodel::folder::selects_folder(s) || s.model.starts_with("mlx/") || (!s.model_path.is_empty() && Path::new(&s.model_path).is_dir())
}

/// `put_settings`: selecting an MLX model on a system that does not support it is `err_mlx_platform` (400). The switch of
/// the engine is NOT done here (`&Settings` is read only): an MLX model with `engine_kind == "llama"` is accepted and the
/// start of that engine answers `err_mlx_needs_native`; `use_native_for` below is the helper that does the switch.
pub fn check_settings(s: &Settings, paths: &Paths) -> Result<(), String> {
    if selects_mlx(s) && !mlx_supported() && !selected_dir(s, paths).is_some_and(|d| folder_is_float(&d)) {
        return Err(refusal(s, paths));
    }
    Ok(())
}

/// For a caller that owns the settings: an MLX model needs the own engine, so "llama" becomes "native". Returns true when it
/// changed something (the caller shows a notice).
pub fn use_native_for(s: &mut Settings) -> bool {
    if selects_mlx(s) && s.engine_kind == "llama" {
        s.engine_kind = "native".into();
        return true;
    }
    false
}

fn platform_err() -> String {
    coded("err_mlx_platform", &[], "MLX models run only on macOS")
}

/// "This folder has no model" (`err_mlx_no_model`): the path is not a folder, or it lacks `config.json` or every `.safetensors`.
pub fn no_model_err(shown: &str) -> String {
    coded("err_mlx_no_model", &[shown], format!("This folder has no model (it needs config.json and at least one .safetensors file): {shown}"))
}

/// Why a selection that is not a float folder is refused off macOS. The macOS message is true only for a real model folder
/// (quantized MLX) or a catalog MLX name; anything else gets its own answer (m25, ROADMAP item 10).
pub fn refusal(s: &Settings, paths: &Paths) -> String {
    refusal_for(s, selected_dir(s, paths).is_some())
}

/// `refusal` with the already known fact "the selection resolves to a complete model folder".
pub fn refusal_for(s: &Settings, is_model_folder: bool) -> String {
    let shown = if s.model_path.is_empty() { s.model.as_str() } else { s.model_path.as_str() };
    let catalog_name = s.model_path.is_empty() && s.model.strip_prefix("mlx/").is_some_and(|id| crate::catalog_mlx::find(id).is_some());
    if is_model_folder || catalog_name {
        platform_err()
    } else {
        no_model_err(shown)
    }
}

/// Engine `start` (`engine` is "native" or "llama"): `err_mlx_platform` on an unsupported system, `err_mlx_needs_native` when
/// the llama.cpp engine is asked to load a model folder.
pub fn check_engine_start(s: &Settings, engine: &str, paths: &Paths) -> Result<(), String> {
    if !selects_mlx(s) {
        return Ok(());
    }
    if !mlx_supported() && !selected_dir(s, paths).is_some_and(|d| folder_is_float(&d)) {
        return Err(refusal(s, paths));
    }
    if engine != "native" {
        return Err(coded("err_mlx_needs_native", &[], "MLX models need the own engine (llama.cpp reads only GGUF files)"));
    }
    Ok(())
}

/// CPU only for folder models (owner decision): the processor mode the native engine uses for `path`.
pub fn processor_for(path: &Path, mode: String) -> String {
    if path.is_dir() {
        "cpu".to_string()
    } else {
        mode
    }
}

// Test-only switches that turn one check of `folder_is_float` off (1: all, 2: the tensor types, 3: the config section), so a test can
// prove that the float tests fail without the check. Per thread, so no other test sees it.
#[cfg(test)]
thread_local! { pub(crate) static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
pub(crate) mod testenv {
    use std::sync::Mutex;
    /// `BURITI_TEST_MLX` is process-wide: tests that set it run one at a time.
    pub(crate) static ENV: Mutex<()> = Mutex::new(());

    pub(crate) struct Switch(pub(crate) Option<std::ffi::OsString>);
    impl Switch {
        pub(crate) fn set(v: Option<&str>) -> Switch {
            let old = std::env::var_os("BURITI_TEST_MLX");
            match v {
                Some(v) => std::env::set_var("BURITI_TEST_MLX", v),
                None => std::env::remove_var("BURITI_TEST_MLX"),
            }
            Switch(old)
        }
    }
    impl Drop for Switch {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("BURITI_TEST_MLX", v),
                None => std::env::remove_var("BURITI_TEST_MLX"),
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errcode::code_of;
    use super::testenv::{Switch, ENV};

    fn paths() -> Paths {
        let d = std::env::temp_dir().join("buriti-gate-unused");
        Paths { home: d.clone(), models: d.join("models"), engine_dir: d.join("engine"), history: d.join("history"), settings_file: d.join("settings.json") }
    }

    fn mlx(engine: &str) -> Settings {
        Settings { model: "mlx/qwen3-0.6b-4bit".into(), engine_kind: engine.into(), ..Default::default() }
    }

    fn gguf() -> Settings {
        Settings { model: "a.gguf".into(), engine_kind: "llama".into(), ..Default::default() }
    }

    #[test]
    fn the_switch_opens_the_gate_off_macos() {
        assert!(mlx_supported_with(Some("1")));
        assert_eq!(mlx_supported_with(Some("0")), cfg!(target_os = "macos"));
        assert_eq!(mlx_supported_with(None), cfg!(target_os = "macos"));
    }

    #[test]
    fn the_env_var_is_read_on_every_call() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(Some("1"));
        assert!(mlx_supported() && reason_code().is_none());
        std::env::set_var("BURITI_TEST_MLX", "0");
        assert_eq!(mlx_supported(), cfg!(target_os = "macos"));
        assert_eq!(reason_code().is_none(), cfg!(target_os = "macos"));
    }

    #[test]
    fn settings_with_an_mlx_model_are_refused_without_the_gate() {
        if cfg!(target_os = "macos") {
            return;
        }
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(None);
        for engine in ["native", "llama"] {
            let e = check_settings(&mlx(engine), &paths()).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{e}");
        }
        // a model path that is a directory counts as well; a directory that holds no model has its own answer (m25)
        let dir = std::env::temp_dir();
        let s = Settings { model_path: dir.display().to_string(), engine_kind: "native".into(), ..Default::default() };
        assert_eq!(code_of(&check_settings(&s, &paths()).unwrap_err()).as_deref(), Some("err_mlx_no_model"));
        // a GGUF is never affected
        assert!(check_settings(&gguf(), &paths()).is_ok());
        assert!(check_settings(&Settings::default(), &paths()).is_ok());
    }

    #[test]
    fn settings_are_accepted_with_the_gate_open() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(Some("1"));
        assert!(check_settings(&mlx("native"), &paths()).is_ok());
        assert!(check_settings(&mlx("llama"), &paths()).is_ok());
        assert!(check_settings(&gguf(), &paths()).is_ok());
    }

    #[test]
    fn engine_start_is_refused_for_both_engines_without_the_gate() {
        if cfg!(target_os = "macos") {
            return;
        }
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(None);
        for engine in ["native", "llama"] {
            let e = check_engine_start(&mlx(engine), engine, &paths()).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{engine}: {e}");
        }
        assert!(check_engine_start(&gguf(), "llama", &paths()).is_ok());
        assert!(check_engine_start(&gguf(), "native", &paths()).is_ok());
    }

    #[test]
    fn engine_start_needs_the_native_engine_with_the_gate_open() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(Some("1"));
        assert!(check_engine_start(&mlx("native"), "native", &paths()).is_ok());
        let e = check_engine_start(&mlx("llama"), "llama", &paths()).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_mlx_needs_native"), "{e}");
        // GGUF stays free on both
        assert!(check_engine_start(&gguf(), "llama", &paths()).is_ok());
    }

    #[test]
    fn llama_is_switched_to_native_for_a_folder_model_only() {
        let mut s = mlx("llama");
        assert!(use_native_for(&mut s));
        assert_eq!(s.engine_kind, "native");
        assert!(!use_native_for(&mut s));
        let mut g = gguf();
        assert!(!use_native_for(&mut g));
        assert_eq!(g.engine_kind, "llama");
    }

    #[test]
    fn folders_are_cpu_only() {
        let dir = std::env::temp_dir();
        assert_eq!(processor_for(&dir, "gpu".into()), "cpu");
        assert_eq!(processor_for(&dir, "auto".into()), "cpu");
        assert_eq!(processor_for(Path::new("model.gguf"), "gpu".into()), "gpu");
    }

    // ---- Safetensors tab: float folders are allowed on every platform, MLX-quantized ones are not (m6)
    use crate::hfmodel::testkit_model::{float_dir, mlx_dir_with, spec_qwen3, Extra, TinySpec};
    use crate::hfmodel::testkit::write_text;

    fn at(dir: &Path, engine: &str) -> Settings {
        Settings { model_path: dir.display().to_string(), engine_kind: engine.into(), ..Default::default() }
    }

    #[test]
    fn a_folder_is_float_only_when_the_folder_says_so() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let f = float_dir(&spec, 3, &Extra::default());
        assert!(folder_is_float(&f.path));
        let q = mlx_dir_with(&spec, 3, 32, &Extra { bits: 4, ..Default::default() }, &|_| {}, &|_| {}).unwrap();
        assert!(!folder_is_float(&q.path), "packed U32 weights and a quantization section are not float");
        // the name decides nothing: the same float folder under an MLX-looking name is still float, a quantized one under a float name is not
        // a quantization section alone is enough, even when every tensor is float
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(f.path.join("config.json")).unwrap()).unwrap();
        for key in ["quantization", "quantization_config"] {
            let mut c = cfg.clone();
            c[key] = serde_json::json!({ "bits": 4, "group_size": 64 });
            let g = float_dir(&spec, 3, &Extra::default());
            write_text(&g.path, "config.json", &c.to_string());
            assert!(!folder_is_float(&g.path), "{key}");
        }
        // unreadable things are "not float", never a panic
        let e = crate::hfmodel::testkit::tmp_dir("gate-empty");
        assert!(!folder_is_float(&e.path));
        write_text(&e.path, "config.json", "{}");
        assert!(!folder_is_float(&e.path), "no weights");
        write_text(&e.path, "model.safetensors", "not a safetensors file at all");
        assert!(!folder_is_float(&e.path));
        write_text(&e.path, "config.json", "﻿[1,2");
        assert!(!folder_is_float(&e.path));
        assert!(!folder_is_float(Path::new("/no/such/folder")));
    }

    #[test]
    fn off_macos_a_float_folder_is_accepted_and_an_mlx_folder_is_not() {
        if cfg!(target_os = "macos") {
            return;
        }
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(None);
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let f = float_dir(&spec, 5, &Extra::default());
        let q = mlx_dir_with(&spec, 5, 32, &Extra { bits: 4, ..Default::default() }, &|_| {}, &|_| {}).unwrap();
        for engine in ["native", "llama"] {
            assert!(check_settings(&at(&f.path, engine), &paths()).is_ok(), "{engine}");
            let e = check_settings(&at(&q.path, engine), &paths()).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{e}");
        }
        assert!(check_engine_start(&at(&f.path, "native"), "native", &paths()).is_ok());
        let e = check_engine_start(&at(&f.path, "llama"), "llama", &paths()).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_mlx_needs_native"), "a float folder still needs the own engine: {e}");
        let e = check_engine_start(&at(&q.path, "native"), "native", &paths()).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{e}");
        // the same through the models folder name (mlx/<id>)
        let home = crate::hfmodel::testkit::tmp_dir("gate-home");
        let models = home.path.join("models");
        let p = Paths { home: home.path.clone(), models: models.clone(), engine_dir: home.path.join("engine"), history: home.path.join("history"), settings_file: home.path.join("settings.json") };
        let float_in = models.join("mlx").join("st-tiny");
        let quant_in = models.join("mlx").join("q-tiny");
        for (src, dst) in [(&f.path, &float_in), (&q.path, &quant_in)] {
            std::fs::create_dir_all(dst).unwrap();
            for en in std::fs::read_dir(src).unwrap().flatten() {
                std::fs::copy(en.path(), dst.join(en.file_name())).unwrap();
            }
        }
        let named = |n: &str| Settings { model: n.into(), engine_kind: "native".into(), ..Default::default() };
        assert!(check_settings(&named("mlx/st-tiny"), &p).is_ok());
        assert_eq!(code_of(&check_settings(&named("mlx/q-tiny"), &p).unwrap_err()).as_deref(), Some("err_mlx_platform"));
        assert_eq!(code_of(&check_settings(&named("mlx/missing"), &p).unwrap_err()).as_deref(), Some("err_mlx_no_model"));
        // the listing marks the float one supported and the quantized one not
        let list = crate::hfmodel::folder::list_installed(&p);
        let sup = |n: &str| list.iter().find(|v| v["name"] == n).map(|v| v["supported"].clone());
        assert_eq!(sup("mlx/st-tiny"), Some(serde_json::json!(true)));
        assert_eq!(sup("mlx/q-tiny"), Some(serde_json::json!(false)));
    }

    #[test]
    fn planted_bugs_in_the_float_check_are_caught_by_the_float_tests() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let packed = mlx_dir_with(&spec, 3, 32, &Extra { bits: 4, ..Default::default() }, &|_| {}, &|_| {}).unwrap();
        // config says float, the weights are packed U32: only the tensor types can tell
        let liar = mlx_dir_with(&spec, 3, 32, &Extra { bits: 4, ..Default::default() }, &|c| { c.as_object_mut().unwrap().remove("quantization"); }, &|_| {}).unwrap();
        // weights are float, the config declares a quantization: only the config can tell
        let declared = float_dir(&spec, 3, &Extra::default());
        let mut c: serde_json::Value = serde_json::from_slice(&std::fs::read(declared.path.join("config.json")).unwrap()).unwrap();
        c["quantization"] = serde_json::json!({ "bits": 4, "group_size": 64 });
        write_text(&declared.path, "config.json", &c.to_string());
        let refuses = |d: &Path| folder_is_float(d) == false;
        assert!(refuses(&packed.path) && refuses(&liar.path) && refuses(&declared.path), "without a planted bug all three are refused");
        for (bug, dir) in [(1u8, &packed.path), (2, &liar.path), (3, &declared.path)] {
            PLANT.with(|p| p.set(bug));
            let caught = std::panic::catch_unwind(|| assert!(refuses(dir.as_path()))).is_err();
            PLANT.with(|p| p.set(0));
            assert!(caught, "planted bug {bug} was not caught");
        }
    }

    #[test]
    fn with_the_test_switch_every_folder_is_allowed_as_before() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(Some("1"));
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let q = mlx_dir_with(&spec, 6, 32, &Extra { bits: 4, ..Default::default() }, &|_| {}, &|_| {}).unwrap();
        assert!(folder_allowed(&q.path));
        assert!(check_settings(&at(&q.path, "native"), &paths()).is_ok());
    }

    // ---- m25 (ROADMAP item 10): "this folder has no model" is not "MLX runs only on macOS"
    #[test]
    fn off_macos_a_folder_that_is_not_a_model_has_its_own_error_and_a_quantized_one_keeps_the_macos_one() {
        if cfg!(target_os = "macos") {
            return;
        }
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(None);
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let q = mlx_dir_with(&spec, 7, 32, &Extra { bits: 4, ..Default::default() }, &|_| {}, &|_| {}).unwrap();
        let empty = crate::hfmodel::testkit::tmp_dir("gate-nomodel");
        let cfg_only = crate::hfmodel::testkit::tmp_dir("gate-cfgonly");
        write_text(&cfg_only.path, "config.json", "{}");
        for engine in ["native", "llama"] {
            for dir in [&empty.path, &cfg_only.path] {
                let e = check_settings(&at(dir, engine), &paths()).unwrap_err();
                assert_eq!(code_of(&e).as_deref(), Some("err_mlx_no_model"), "{e}");
                assert!(crate::errcode::english(&e).starts_with("This folder has no model"), "{e}");
                assert!(!crate::errcode::english(&e).contains("macOS"), "{e}");
                let e = check_engine_start(&at(dir, engine), engine, &paths()).unwrap_err();
                assert_eq!(code_of(&e).as_deref(), Some("err_mlx_no_model"), "{e}");
            }
            let e = check_settings(&at(&q.path, engine), &paths()).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{e}");
            let e = check_engine_start(&at(&q.path, engine), engine, &paths()).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{e}");
        }
        // a catalog MLX name that is not installed keeps the macOS explanation; an unknown name does not
        let named = |n: &str| Settings { model: n.into(), engine_kind: "native".into(), ..Default::default() };
        let first = crate::catalog_mlx::MLX_CATALOG[0].id;
        assert_eq!(code_of(&check_settings(&named(&format!("mlx/{first}")), &paths()).unwrap_err()).as_deref(), Some("err_mlx_platform"));
        assert_eq!(code_of(&check_settings(&named("mlx/not-a-catalog-id"), &paths()).unwrap_err()).as_deref(), Some("err_mlx_no_model"));
    }
}
