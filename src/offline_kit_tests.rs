//! D147: the offline kit list matches the compiled data exactly, carries no secrets and no local paths.

use std::collections::HashSet;

use super::*;

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[test]
fn every_downloadable_file_is_listed_once_with_its_hash_size_and_url() {
    let v = files();
    // every row is complete
    for r in &v {
        assert!(is_hex64(r["sha256"].as_str().unwrap()), "{r}");
        assert!(r["size"].as_u64().unwrap() > 0, "{r}");
        assert!(r["url"].as_str().unwrap().starts_with("https://"), "{r}");
        assert!(!r["file"].as_str().unwrap().is_empty() && !r["file"].as_str().unwrap().contains(['/', '\\']), "{r}");
    }
    // the count follows from the data: a split model is its shards (not its first-shard row), a vision or audio model adds its mmproj
    let splits = catalog::SPLITS.len();
    let shards: usize = catalog::SPLITS.iter().map(|s| s.parts.len()).sum();
    let expected = catalog::CATALOG.len() - splits + shards + catalog::MMPROJ.len() + whisper::models::MODELS.len() + 1 /* the voice detection file */ + catalog_mlx::MLX_CATALOG.iter().map(|e| e.files.len()).sum::<usize>();
    assert_eq!(v.len(), expected);
    // no file twice in the same folder (the app would overwrite it)
    let mut seen = HashSet::new();
    for r in &v {
        assert!(seen.insert((r["folder"].as_str().unwrap().to_string(), r["file"].as_str().unwrap().to_string())), "{r}");
    }
    // spot checks against the sources of truth
    let q = catalog::find("qwen3-0.6b").expect("catalog id");
    let row = v.iter().find(|r| r["kind"] == "model" && r["id"] == "qwen3-0.6b").unwrap();
    assert_eq!((row["file"].as_str(), row["sha256"].as_str(), row["size"].as_u64(), row["url"].as_str(), row["license"].as_str()), (Some(q.file), Some(q.sha256), Some(q.size), Some(q.url), Some(q.license)));
    let m = &catalog::MMPROJ[0];
    let e = catalog::find(m.model_id).unwrap();
    let row = v.iter().find(|r| r["kind"] == "mmproj" && r["id"] == m.model_id).unwrap();
    assert_eq!((row["file"].as_str(), row["sha256"].as_str()), (Some(catalog::mmproj_file(e).as_str()), Some(m.sha256)));
    let s = &catalog::SPLITS[0];
    assert_eq!(v.iter().filter(|r| r["kind"] == "model-part" && r["id"] == s.model_id).count(), s.parts.len());
    assert!(!v.iter().any(|r| r["kind"] == "model" && r["id"] == s.model_id), "a split model is listed by its shards only");
    let w = &whisper::models::MODELS[0];
    let row = v.iter().find(|r| r["kind"] == "whisper-model" && r["id"] == w.id).unwrap();
    assert_eq!((row["folder"].as_str(), row["sha256"].as_str()), (Some("whisper-models"), Some(w.sha256)));
}

#[test]
fn the_kit_names_the_hosts_the_packages_and_nothing_private() {
    let k = kit();
    assert_eq!(k["app"], "buriti");
    assert_eq!(k["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(k["hosts"], netfail::hosts_json());
    let pk = k["packages"].as_array().unwrap();
    let kinds: Vec<&str> = pk.iter().map(|p| p["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["llama.cpp", "whisper.cpp", "llama.cpp-cuda"]);
    assert_eq!(pk[0]["folder"], "engine");
    assert_eq!(pk[1]["folder"], "whisper-engine");
    // the text carries no local path, no user name, no key
    let text = k.to_string();
    for bad in ["C:\\", "/home/", "/Users/", "api-key", "BURITI_KEY", "X-Buriti", "session", "password", "secret"] {
        assert!(!text.contains(bad), "{bad}");
    }
    if let Ok(user) = std::env::var("USERNAME").or_else(|_| std::env::var("USER")) {
        if user.len() > 3 {
            assert!(!text.to_lowercase().contains(&user.to_lowercase()), "the user name is in the kit");
        }
    }
}

/// Writes the kit to `BURITI_KIT_OUT` (for `node tools/offline-kit.test.js` with `BURITI_KIT_JSON`).
#[test]
#[ignore = "diagnostic: BURITI_KIT_OUT=<file> cargo test dump_kit -- --ignored"]
fn dump_kit() {
    let out = std::env::var("BURITI_KIT_OUT").expect("BURITI_KIT_OUT");
    std::fs::write(out, serde_json::to_vec_pretty(&kit()).unwrap()).unwrap();
}
