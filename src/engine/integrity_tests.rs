//! SUP-02: the engine package manifest. Plants (`BURITI_PLANT_A39_ENG`): 6 the launch check is skipped (caught by
//! `a_changed_package_is_refused_at_launch`), 7 a changed file with the same size passes (`a_tampered_package_is_refused_...`),
//! 8 a library the manifest does not know passes (same test), 12 the cache is never used (`a_second_verification_hashes_nothing`),
//! 13 a missing manifest is not created (`a_package_without_a_manifest_...`).

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

static N: AtomicUsize = AtomicUsize::new(0);

/// A temp data folder with a package folder `engine/` in it.
struct Home(PathBuf);

impl Home {
    fn new(tag: &str) -> Home {
        let p = std::env::temp_dir().join(format!("buriti-integrity-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(p.join("engine").join("sub")).unwrap();
        Home(p)
    }
    fn root(&self) -> PathBuf {
        self.0.join("engine")
    }
    fn server(&self) -> PathBuf {
        self.root().join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" })
    }
    /// a package with an executable, two libraries and a file that is neither
    fn package(&self) -> &Home {
        std::fs::write(self.server(), b"server-bytes").unwrap();
        std::fs::write(self.root().join("ggml.dll"), b"ggml-bytes").unwrap();
        std::fs::write(self.root().join("sub").join("libx.so.1"), b"libx-bytes").unwrap();
        std::fs::write(self.root().join("readme.txt"), b"hello").unwrap();
        self
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Rewrites a file with `bytes` and moves its modified time well away from the old one (the cache looks at it).
fn rewrite(p: &Path, bytes: &[u8]) {
    std::fs::write(p, bytes).unwrap();
    let f = std::fs::OpenOptions::new().write(true).open(p).unwrap();
    f.set_modified(SystemTime::now() + std::time::Duration::from_secs(3600)).unwrap();
}

#[test]
fn the_manifest_names_the_executable_and_the_libraries_and_lives_outside_the_package() {
    let h = Home::new("record");
    h.package();
    record(&h.root()).unwrap();
    let mp = manifest_path_for(&h.root()).unwrap();
    assert!(mp.is_file() && !mp.starts_with(h.root()), "beside the package folder, not inside it: {}", mp.display());
    let m: Manifest = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    let keys: Vec<&str> = m.files.keys().map(String::as_str).collect();
    let exe = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    assert_eq!(keys, ["ggml.dll", exe, "sub/libx.so.1"], "sorted by name: the files that are neither the executable nor a library are left out");
    assert!(m.files.values().all(|e| e.sha256.len() == 64), "every file of this size is hashed");
    assert_eq!(m.files["ggml.dll"].size, 10);
    verify_package(&h.root()).expect("the package as installed passes");
    // a file that is neither an executable nor a library may change
    std::fs::write(h.root().join("readme.txt"), b"changed").unwrap();
    verify_package(&h.root()).expect("a text file is not part of the check");
}

#[test]
fn a_package_without_a_manifest_is_trusted_once_and_a_manifest_is_recorded() {
    let h = Home::new("old");
    h.package();
    let mp = manifest_path_for(&h.root()).unwrap();
    assert!(!mp.exists());
    verify_package(&h.root()).expect("an older package is trusted as it is");
    assert!(mp.is_file(), "the manifest is created (13: it was not)");
    // from now on a change is seen
    rewrite(&h.root().join("ggml.dll"), b"other-bytes!");
    let e = verify_package(&h.root()).unwrap_err();
    assert!(e.contains("err_engine_tampered") && e.contains("ggml.dll"), "{e}");
}

#[test]
fn a_tampered_package_is_refused_whatever_the_change() {
    // different size
    let h = Home::new("size");
    h.package();
    record(&h.root()).unwrap();
    std::fs::write(h.root().join("ggml.dll"), b"longer than before").unwrap();
    let e = verify_package(&h.root()).unwrap_err();
    assert!(e.contains("err_engine_tampered") && e.contains("ggml.dll"), "{e}");

    // the SAME size and another content (7), after a first good verification
    let h = Home::new("same");
    h.package();
    record(&h.root()).unwrap();
    verify_package(&h.root()).unwrap();
    rewrite(&h.server(), b"SERVER-BYTES"); // 12 bytes, like "server-bytes"
    let e = verify_package(&h.root()).unwrap_err();
    assert!(e.contains("err_engine_tampered"), "{e}");

    // a missing file
    let h = Home::new("gone");
    h.package();
    record(&h.root()).unwrap();
    std::fs::remove_file(h.root().join("sub").join("libx.so.1")).unwrap();
    let e = verify_package(&h.root()).unwrap_err();
    assert!(e.contains("libx.so.1"), "{e}");

    // a library that was not there (8)
    let h = Home::new("extra");
    h.package();
    record(&h.root()).unwrap();
    std::fs::write(h.root().join("evil.dll"), b"x").unwrap();
    let e = verify_package(&h.root()).unwrap_err();
    assert!(e.contains("evil.dll"), "{e}");

    // a manifest that cannot be read is not a pass
    let h = Home::new("junk");
    h.package();
    record(&h.root()).unwrap();
    std::fs::write(manifest_path_for(&h.root()).unwrap(), b"{ not json").unwrap();
    assert!(verify_package(&h.root()).unwrap_err().contains("err_engine_tampered"));
}

#[test]
fn a_changed_package_is_refused_at_launch() {
    let h = Home::new("launch");
    h.package();
    // BURITI_ENGINE is the owner's own path: not checked (and not changed here, other tests run at the same time)
    if std::env::var_os("BURITI_ENGINE").is_some() {
        return;
    }
    record(&h.root()).unwrap();
    verify_for_launch(&h.server()).expect("as installed");
    std::fs::write(h.server(), b"a different server").unwrap();
    let e = verify_for_launch(&h.server()).unwrap_err(); // 6: the check is skipped
    assert!(e.contains("err_engine_tampered"), "{e}");
    // a binary that is not in a package folder is not this program's to check
    let other = std::env::temp_dir().join("buriti-integrity-elsewhere").join("llama-server");
    verify_for_launch(&other).expect("not a package folder");
}

#[test]
fn a_second_verification_hashes_nothing() {
    let h = Home::new("cache");
    h.package();
    record(&h.root()).unwrap();
    let (mut first, mut second) = (0, 0);
    verify_package_counted(&h.root(), &mut first).unwrap();
    verify_package_counted(&h.root(), &mut second).unwrap();
    assert_eq!(first, 3, "the first start hashes the three files");
    assert_eq!(second, 0, "the second one reads only the sizes and times (12: it hashed again)");
    // a file that changed (size and time) is hashed again and found
    rewrite(&h.root().join("ggml.dll"), b"other-bytes!");
    let mut third = 0;
    assert!(verify_package_counted(&h.root(), &mut third).is_err());
}

#[test]
fn the_package_folder_is_the_engine_or_the_cuda_one_and_big_files_are_not_hashed() {
    let p = |s: &str| package_root(Path::new(s));
    assert_eq!(p("/d/engine/llama-server"), Some(PathBuf::from("/d/engine")));
    assert_eq!(p("/d/engine-cuda/bin/llama-server"), Some(PathBuf::from("/d/engine-cuda")));
    assert_eq!(p("/d/other/llama-server"), None);
    assert_eq!(manifest_path_for(Path::new("/d/engine")), Some(PathBuf::from("/d/engine.manifest.json")));
    assert_eq!(manifest_path_for(Path::new("/d/engine-cuda")), Some(PathBuf::from("/d/engine-cuda.manifest.json")));
    assert!(needs_hash(1024) && needs_hash(MAX_HASH_BYTES) && !needs_hash(MAX_HASH_BYTES + 1));
    for (name, yes) in [("llama-server", true), ("LLAMA-SERVER.EXE", true), ("ggml-cpu.dll", true), ("libggml.so", true), ("libllama.so.0", true), ("libllama.dylib", true), ("readme.txt", false), ("llama-bench.exe", false), ("model.gguf", false)] {
        assert_eq!(is_loadable(name), yes, "{name}");
    }
    // an entry of a big file is checked by size only
    let h = Home::new("big");
    h.package();
    let mut m = build(&h.root()).unwrap();
    m.files.get_mut("ggml.dll").unwrap().sha256 = String::new();
    std::fs::write(h.root().join("ggml.dll"), b"ggml-BYTES").unwrap(); // same size, other bytes
    check(&h.root(), &m).expect("size only");
    std::fs::write(h.root().join("ggml.dll"), b"longer").unwrap();
    assert!(check(&h.root(), &m).is_err());
}
