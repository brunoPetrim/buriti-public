//! The macOS gate of the MLX feature (task T6). One function decides; the product entry points call the `check_*` ones.
//! Everything under `hfmodel/` compiles and is tested on every platform; `Model::load(folder)` does NOT check the gate
//! (the tests load synthetic folders on Windows). Catalog and listing endpoints are data only and work everywhere.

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
pub fn check_settings(s: &Settings, _paths: &Paths) -> Result<(), String> {
    if selects_mlx(s) && !mlx_supported() {
        return Err(platform_err());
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

/// Engine `start` (`engine` is "native" or "llama"): `err_mlx_platform` on an unsupported system, `err_mlx_needs_native` when
/// the llama.cpp engine is asked to load a model folder.
pub fn check_engine_start(s: &Settings, engine: &str) -> Result<(), String> {
    if !selects_mlx(s) {
        return Ok(());
    }
    if !mlx_supported() {
        return Err(platform_err());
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
        // a model path that is a directory counts as well
        let dir = std::env::temp_dir();
        let s = Settings { model_path: dir.display().to_string(), engine_kind: "native".into(), ..Default::default() };
        assert_eq!(code_of(&check_settings(&s, &paths()).unwrap_err()).as_deref(), Some("err_mlx_platform"));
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
            let e = check_engine_start(&mlx(engine), engine).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_platform"), "{engine}: {e}");
        }
        assert!(check_engine_start(&gguf(), "llama").is_ok());
        assert!(check_engine_start(&gguf(), "native").is_ok());
    }

    #[test]
    fn engine_start_needs_the_native_engine_with_the_gate_open() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _s = Switch::set(Some("1"));
        assert!(check_engine_start(&mlx("native"), "native").is_ok());
        let e = check_engine_start(&mlx("llama"), "llama").unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_mlx_needs_native"), "{e}");
        // GGUF stays free on both
        assert!(check_engine_start(&gguf(), "llama").is_ok());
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
}
