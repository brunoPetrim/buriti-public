//! Model folders: the rule "is this a Hugging Face / MLX model folder" lives ONLY here (task T1).
//!
//! Identity: `Settings.model == "mlx/<id>"` (a folder in `models/mlx/<id>/`) or `Settings.model_path` = an ABSOLUTE directory
//! with `config.json` + `*.safetensors`. Never copied: the path is pointed at. A GGUF-only installation behaves exactly as
//! before: a settings value that is not a folder never selects one.
//!
//! Precedence (the same as for GGUF files, "a free path wins over the models folder"): when `model_path` is set it alone
//! decides; `model` is looked at only when `model_path` is empty.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::config::{Paths, Settings};

/// Prefix of a model that lives in `models/mlx/`.
const PREFIX: &str = "mlx/";
/// Suffix of the folder a download is filled in before the atomic rename (see `download::mlx_folder`): never a model.
const PARTDIR: &str = ".partdir";

/// The id of `"mlx/<id>"`: `[A-Za-z0-9._-]{1,100}`, no `..`, not just `.`.
fn id_of(name: &str) -> Option<&str> {
    let id = name.strip_prefix(PREFIX)?;
    let ok = (1..=100).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) && !id.contains("..") && id != ".";
    ok.then_some(id)
}

/// `"mlx/<id>"` with a plain id (`[A-Za-z0-9._-]{1,100}`, no `..`).
pub fn is_mlx_name(name: &str) -> bool {
    id_of(name).is_some()
}

/// A directory with `config.json` and at least one `*.safetensors`.
pub fn is_hf_dir(path: &Path) -> bool {
    has_config(path) && has_safetensors(path)
}

fn has_config(dir: &Path) -> bool {
    dir.join("config.json").is_file()
}

fn is_shard(p: &Path) -> bool {
    p.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors")) && p.is_file()
}

fn has_safetensors(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| rd.filter_map(|e| e.ok()).any(|e| is_shard(&e.path())))
}

/// The folder of an installed `mlx/<id>` (an in-progress download, `<id>.partdir`, is never one).
fn installed_dir(models: &Path, name: &str) -> Option<PathBuf> {
    let id = id_of(name).filter(|id| !id.to_ascii_lowercase().ends_with(PARTDIR))?;
    Some(models.join("mlx").join(id))
}

/// Does `s` select a folder model (`model_path` is an `is_hf_dir`, or, with no `model_path`, `model` is an `mlx/<id>` name)?
/// A `model_path` that is a `.gguf` file selects the file, whatever `model` says.
pub fn selects_folder(s: &Settings) -> bool {
    if !s.model_path.is_empty() {
        return is_hf_dir(Path::new(&s.model_path));
    }
    is_mlx_name(&s.model)
}

/// The directory the settings point at (only called when `selects_folder`). `err_mlx_dir_invalid` when it is not a directory
/// (or the name/path is not acceptable); `err_mlx_incomplete` when `config.json` or the safetensors are missing.
pub fn resolve(paths: &Paths, s: &Settings) -> Result<PathBuf, String> {
    let dir = if !s.model_path.is_empty() {
        let p = Path::new(&s.model_path);
        crate::fsafe::local_abs_path(p)?; // NET-07
        if s.model_path.contains('\0') || !p.is_absolute() {
            return Err(invalid(&s.model_path));
        }
        p.to_path_buf()
    } else {
        installed_dir(&paths.models, &s.model).ok_or_else(|| invalid(&s.model))?
    };
    if !dir.is_dir() {
        return Err(invalid(&dir.display().to_string()));
    }
    if !has_config(&dir) || !has_safetensors(&dir) {
        let d = dir.display().to_string();
        return Err(crate::errcode::coded("err_mlx_incomplete", &[&d], format!("The model folder is incomplete (it needs config.json and at least one .safetensors file): {d}")));
    }
    Ok(dir)
}

fn invalid(what: &str) -> String {
    crate::errcode::coded("err_mlx_dir_invalid", &[what], format!("Not a valid model folder: {what}"))
}

/// Is `name` (`mlx/<id>`) an installed folder under `models`?
pub fn present(models: &Path, name: &str) -> bool {
    installed_dir(models, name).is_some_and(|d| is_hf_dir(&d))
}

/// Sum of the sizes of the safetensors of a folder (0 when unreadable).
pub fn weights_bytes(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.filter_map(|e| e.ok())
        .filter(|e| is_shard(&e.path()))
        .map(|e| e.metadata().map(|m| m.len()).unwrap_or(0))
        .fold(0u64, u64::saturating_add)
}

/// Size of a model path: a file's length, or `weights_bytes` of a folder. Real (files behave as `metadata(p).len()`).
pub fn bytes_of(path: &Path) -> u64 {
    if path.is_dir() {
        weights_bytes(path)
    } else {
        std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
    }
}

/// Entries of `GET /api/models` for the installed folders: `{ name: "mlx/<id>", kind: "mlx", size, supported, fit, source }`,
/// sorted by name. `fit` stays null until the fit estimate can describe a folder (T6); `source` is null (no provenance note
/// is kept for folders yet).
pub fn list_installed(paths: &Paths) -> Vec<Value> {
    let Ok(rd) = std::fs::read_dir(paths.models.join("mlx")) else { return Vec::new() };
    let supported = super::gate::mlx_supported();
    let mut out: Vec<(String, u64, bool)> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = format!("{PREFIX}{}", e.file_name().to_str()?);
            let dir = installed_dir(&paths.models, &name)?;
            (dir.is_dir() && is_hf_dir(&dir)).then(|| (name, weights_bytes(&dir), supported || super::gate::folder_is_float(&dir)))
        })
        .collect();
    out.sort();
    out.into_iter().map(|(name, size, supported)| json!({ "name": name, "kind": "mlx", "size": size, "supported": supported, "fit": Value::Null, "source": Value::Null })).collect()
}

/// The layout of a folder as a metadata-only virtual GGUF (config + tokenizer arrays skipped, NO weights read): for `fit.rs`.
pub fn meta_only(dir: &Path) -> Result<crate::native::gguf::Gguf, String> {
    super::arch::build_virtual_gguf(dir, &super::arch::BuildOpts { meta_only: true, ..Default::default() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hfmodel::testkit::{tmp_dir, write_text};

    fn paths(home: &Path) -> Paths {
        Paths {
            home: home.to_path_buf(),
            models: home.join("models"),
            engine_dir: home.join("engine"),
            history: home.join("history"),
            settings_file: home.join("settings.json"),
        }
    }

    fn model_dir(models: &Path, id: &str) -> PathBuf {
        let d = models.join("mlx").join(id);
        std::fs::create_dir_all(&d).unwrap();
        write_text(&d, "config.json", "{}");
        std::fs::write(d.join("model.safetensors"), vec![0u8; 100]).unwrap();
        d
    }

    fn code(r: Result<PathBuf, String>) -> String {
        match r {
            Ok(p) => format!("OK {}", p.display()),
            Err(e) => crate::errcode::code_of(&e).unwrap_or_else(|| format!("UNCODED {e}")),
        }
    }

    #[test]
    fn is_mlx_name_truth_table() {
        let long_ok = format!("mlx/{}", "a".repeat(100));
        let long_bad = format!("mlx/{}", "a".repeat(101));
        for good in ["mlx/Qwen2.5-0.5B-Instruct-4bit", "mlx/a", "mlx/a.b_c-d", "mlx/.hidden", "mlx/x.", "mlx/7", long_ok.as_str()] {
            assert!(is_mlx_name(good), "{good}");
        }
        for bad in [
            "",
            "mlx",
            "mlx/",
            "mlx//",
            "mlx/..",
            "mlx/../x",
            "mlx/a/..",
            "mlx/a..b",
            "mlx/.",
            "mlx/a/b",
            "mlx/a\\b",
            "mlx\\a",
            "MLX/a",
            "/mlx/a",
            "mlx/a b",
            "mlx/a\0b",
            "mlx/\0",
            "mlx/a\n",
            "mlx/caf\u{e9}",
            "mlx/a:b",
            "mlx/C:",
            "C:\\models\\mlx\\a",
            "/abs/path",
            "model.gguf",
            "qwen.gguf",
            long_bad.as_str(),
        ] {
            assert!(!is_mlx_name(bad), "{bad:?}");
        }
    }

    #[test]
    fn is_hf_dir_truth_table() {
        let t = tmp_dir("fo-hf");
        let d = &t.path;
        assert!(!is_hf_dir(d), "empty folder");
        write_text(d, "config.json", "{}");
        assert!(!is_hf_dir(d), "config only");
        std::fs::write(d.join("model.safetensors"), b"x").unwrap();
        assert!(is_hf_dir(d));
        std::fs::remove_file(d.join("config.json")).unwrap();
        assert!(!is_hf_dir(d), "safetensors only");
        write_text(d, "config.json", "{}");
        std::fs::remove_file(d.join("model.safetensors")).unwrap();
        std::fs::write(d.join("model.bin"), b"x").unwrap();
        std::fs::write(d.join("model.safetensors.index.json"), b"{}").unwrap();
        assert!(!is_hf_dir(d), "other extensions");
        std::fs::create_dir(d.join("dir.safetensors")).unwrap();
        assert!(!is_hf_dir(d), "a directory is not a shard");
        std::fs::write(d.join("UPPER.SAFETENSORS"), b"x").unwrap();
        assert!(is_hf_dir(d), "extension case");
        // not a directory / does not exist / odd paths
        assert!(!is_hf_dir(&d.join("config.json")), "a file");
        assert!(!is_hf_dir(&d.join("nope")));
        assert!(!is_hf_dir(Path::new("")));
        assert!(!is_hf_dir(Path::new("relative/path")));
        assert!(!is_hf_dir(Path::new("a\0b")));
        // a config.json that is a directory does not count
        let u = tmp_dir("fo-hf2");
        std::fs::create_dir(u.path.join("config.json")).unwrap();
        std::fs::write(u.path.join("m.safetensors"), b"x").unwrap();
        assert!(!is_hf_dir(&u.path));
    }

    #[test]
    fn selects_folder_and_precedence() {
        let t = tmp_dir("fo-sel");
        let folder = model_dir(&t.path.join("models"), "m");
        let s = |model: &str, path: &str| Settings { model: model.into(), model_path: path.into(), ..Settings::default() };
        assert!(!selects_folder(&s("", "")));
        assert!(!selects_folder(&s("qwen.gguf", "")));
        assert!(selects_folder(&s("mlx/m", "")));
        assert!(selects_folder(&s("mlx/anything-even-missing", "")), "the name alone selects; resolve says what is wrong");
        assert!(selects_folder(&s("", folder.to_str().unwrap())));
        assert!(selects_folder(&s("qwen.gguf", folder.to_str().unwrap())));
        // a path that is not a folder model: not selected
        assert!(!selects_folder(&s("", t.path.join("models").join("x.gguf").to_str().unwrap())));
        assert!(!selects_folder(&s("", t.path.join("missing").to_str().unwrap())));
        // the free path wins over the name, as for GGUF files
        assert!(!selects_folder(&s("mlx/m", t.path.join("models").join("x.gguf").to_str().unwrap())));
    }

    #[test]
    fn resolve_present_weights_and_list() {
        let t = tmp_dir("fo-res");
        let p = paths(&t.path);
        std::fs::create_dir_all(&p.models).unwrap();
        let s = |model: &str, path: &str| Settings { model: model.into(), model_path: path.into(), ..Settings::default() };
        // nothing installed
        assert!(list_installed(&p).is_empty());
        assert!(!present(&p.models, "mlx/a"));
        assert_eq!(code(resolve(&p, &s("mlx/a", ""))), "err_mlx_dir_invalid");
        // an installed folder
        let a = model_dir(&p.models, "a");
        assert_eq!(code(resolve(&p, &s("mlx/a", ""))), format!("OK {}", a.display()));
        assert!(present(&p.models, "mlx/a"));
        assert_eq!(weights_bytes(&a), 100);
        assert_eq!(bytes_of(&a), 100);
        // a second shard and a non-shard file
        std::fs::write(a.join("model-2.safetensors"), vec![0u8; 50]).unwrap();
        std::fs::write(a.join("tokenizer.json"), vec![0u8; 999]).unwrap();
        assert_eq!(weights_bytes(&a), 150);
        // a free path
        assert_eq!(code(resolve(&p, &s("", a.to_str().unwrap()))), format!("OK {}", a.display()));
        assert_eq!(code(resolve(&p, &s("", "relative/dir"))), "err_mlx_dir_invalid");
        assert_eq!(code(resolve(&p, &s("", t.path.join("nope").to_str().unwrap()))), "err_mlx_dir_invalid");
        assert_eq!(code(resolve(&p, &s("", "a\0b"))), "err_mlx_dir_invalid");
        // a path that is a file
        assert_eq!(code(resolve(&p, &s("", a.join("config.json").to_str().unwrap()))), "err_mlx_dir_invalid");
        // bad names never reach the disk
        for n in ["mlx/..", "mlx/../a", "mlx/", "", "qwen.gguf", "mlx/a/b"] {
            assert_eq!(code(resolve(&p, &s(n, ""))), "err_mlx_dir_invalid", "{n:?}");
            assert!(!present(&p.models, n), "{n:?}");
        }
        // incomplete: no config, no safetensors
        std::fs::remove_file(a.join("config.json")).unwrap();
        assert_eq!(code(resolve(&p, &s("mlx/a", ""))), "err_mlx_incomplete");
        assert!(!present(&p.models, "mlx/a"));
        write_text(&a, "config.json", "{}");
        std::fs::remove_file(a.join("model.safetensors")).unwrap();
        std::fs::remove_file(a.join("model-2.safetensors")).unwrap();
        assert_eq!(code(resolve(&p, &s("mlx/a", ""))), "err_mlx_incomplete");
        assert_eq!(code(resolve(&p, &s("", a.to_str().unwrap()))), "err_mlx_incomplete");
        assert_eq!(weights_bytes(&a), 0);
        // an unreadable / missing folder weighs 0; a file weighs its length
        assert_eq!(weights_bytes(&t.path.join("nope")), 0);
        assert_eq!(bytes_of(&a.join("tokenizer.json")), 999);
        assert_eq!(bytes_of(&t.path.join("nope")), 0);
    }

    #[test]
    fn list_installed_shape_sorted_and_filtered() {
        let t = tmp_dir("fo-list");
        let p = paths(&t.path);
        model_dir(&p.models, "zeta");
        model_dir(&p.models, "alpha");
        model_dir(&p.models, "half.partdir"); // a download in progress is not a model
        // not valid: no config; a plain file; an odd name
        std::fs::create_dir_all(p.models.join("mlx").join("empty")).unwrap();
        std::fs::write(p.models.join("mlx").join("stray.txt"), b"x").unwrap();
        let odd = p.models.join("mlx").join("a b");
        std::fs::create_dir_all(&odd).unwrap();
        write_text(&odd, "config.json", "{}");
        std::fs::write(odd.join("m.safetensors"), b"x").unwrap();
        // a GGUF next to it is not listed here
        std::fs::write(p.models.join("m.gguf"), b"GGUF").unwrap();
        let l = list_installed(&p);
        let names: Vec<_> = l.iter().map(|v| v["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(names, ["mlx/alpha", "mlx/zeta"]);
        let e = &l[0];
        assert_eq!(e["kind"], "mlx");
        assert_eq!(e["size"], 100);
        assert_eq!(e["supported"], super::super::gate::mlx_supported());
        assert!(e["fit"].is_null() && e["source"].is_null());
        assert!(!present(&p.models, "mlx/half.partdir"));
        let s = Settings { model: "mlx/half.partdir".into(), ..Settings::default() };
        assert_eq!(code(resolve(&p, &s)), "err_mlx_dir_invalid");
    }

    #[test]
    fn sanitize_accepts_a_folder_path_and_still_rejects_the_rest() {
        let t = tmp_dir("fo-san");
        let folder = model_dir(&t.path.join("models"), "m");
        let with = |path: &str| Settings { model_path: path.into(), ..Settings::default() }.sanitize();
        // an absolute folder is accepted (also with quotes and spaces around, as pasted from the file manager)
        assert!(with(folder.to_str().unwrap()).is_ok());
        assert!(with(&format!("  \"{}\"  ", folder.display())).is_ok());
        // relative path, NUL, a missing folder, a non-gguf file, a folder without safetensors: refused
        assert!(with("models/mlx/m").is_err());
        assert!(with("m.gguf").is_err(), "a relative .gguf");
        assert!(with(&format!("{}\0", folder.display())).is_err());
        assert!(with(t.path.join("nope").to_str().unwrap()).is_err());
        assert!(with(folder.join("config.json").to_str().unwrap()).is_err());
        assert!(with(t.path.join("models").to_str().unwrap()).is_err());
        // an absolute .gguf path is accepted as before (the file need not exist at this point)
        assert!(with(t.path.join("x.gguf").to_str().unwrap()).is_ok());
        // the names: "mlx/<id>" is valid, a path-like or odd one is not
        let name = |n: &str| Settings { model: n.into(), ..Settings::default() }.sanitize();
        assert!(name("mlx/Qwen2.5-0.5B-4bit").is_ok());
        assert!(name("mlx/../x").is_err());
        assert!(name("mlx/").is_err());
        assert!(name("../x.gguf").is_err());
        assert!(name("a/b.gguf").is_err());
        assert!(name("m.gguf").is_ok());
        // model_file: the folder branch, then the GGUF branch unchanged
        let p = paths(&t.path);
        let s = Settings { model_path: folder.display().to_string(), ..Settings::default() };
        assert_eq!(s.model_file(&p).unwrap(), folder);
        let s = Settings { model: "mlx/m".into(), ..Settings::default() };
        assert_eq!(s.model_file(&p).unwrap(), folder);
        let s = Settings { model: "nothing.gguf".into(), ..Settings::default() };
        assert_eq!(crate::errcode::code_of(&s.model_file(&p).unwrap_err()).as_deref(), Some("err_model_missing"));
        assert_eq!(crate::errcode::code_of(&Settings::default().model_file(&p).unwrap_err()).as_deref(), Some("err_no_model"));
    }
}

/// The bytes of a JSON file without a leading UTF-8 byte order mark (EF BB BF): editors on Windows write one, and
/// `serde_json` refuses it as "expected value at line 1 column 1".
pub(crate) fn strip_bom(b: &[u8]) -> &[u8] {
    b.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(b)
}
