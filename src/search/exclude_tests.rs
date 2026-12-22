//! NET-03: the folder that holds the key file is never read or indexed, whatever sits in it (`proxy-password.txt`,
//! `cli-session-*.json`, the API key). Planted defect: `BURITI_PLANT_A39_LAN=6` (only single key files are excluded).

use super::*;
use std::fs;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-a39-{tag}-{}-{}", std::process::id(), crate::history::HistoryStore::new_id()));
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn files_next_to_the_key_file_are_refused_and_skipped() {
    let base = tmp("keydir");
    let (home, keys, docs) = (base.join("home"), base.join("profile"), base.join("docs"));
    for d in [&home, &keys, &docs] {
        fs::create_dir_all(d).unwrap();
    }
    let (key_file, api_file) = (keys.join("key.bin"), keys.join("api-key.txt"));
    fs::write(&key_file, b"k").unwrap();
    fs::write(&api_file, b"buriti-0123456789abcdef0123456789abcdef0123456789abcdef").unwrap();
    fs::write(keys.join("proxy-password.txt"), "not-a-real-password").unwrap();
    fs::write(keys.join("cli-session-8421.json"), "{\"port\":8421}").unwrap();
    fs::write(docs.join("notes.txt"), "hello").unwrap();

    let exclude = protected_roots(&home, &key_file, &api_file);

    // the read route (`read_whole`) refuses each of them, also the files that were never listed one by one
    for name in ["proxy-password.txt", "cli-session-8421.json", "api-key.txt"] {
        let p = keys.join(name).to_string_lossy().to_string();
        assert!(read_whole(&p, &exclude).is_err(), "{name} must be refused by the read route");
    }
    // the folder itself cannot be a walk root
    assert!(walk::walk(&keys.to_string_lossy(), &exclude, walk::Limits::default()).is_err(), "the key folder must not be indexable");
    // a walk over a common parent skips the whole folder but finds the ordinary file
    let w = walk::walk(&base.to_string_lossy(), &exclude, walk::Limits::default()).expect("the walk of the parent folder");
    let names: Vec<String> = w.files.iter().map(|f| f.rel.clone()).collect();
    assert!(names.iter().any(|n| n.ends_with("notes.txt")), "the ordinary file is found: {names:?}");
    assert!(!names.iter().any(|n| n.contains("proxy-password") || n.contains("cli-session") || n.contains("api-key")), "the key folder is skipped: {names:?}");
    // control: an ordinary file is read
    let (_, text) = read_whole(&docs.join("notes.txt").to_string_lossy(), &exclude).expect("an ordinary file reads");
    assert_eq!(text, "hello");
    let _ = fs::remove_dir_all(&base);
}
