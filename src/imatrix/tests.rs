//! Tests of the folder and the names of the importance matrices (A33-IMATRIX), and of the calibration text.
//! Planted bugs (`BURITI_PLANT_A33_IMATRIX=<n>`) and the test that must fail:
//!   18 the name check lets separators and `..` through   -> path_of_refuses_every_name_that_leaves_the_folder
//!   19 delete leaves the record behind                  -> list_reads_the_records_and_delete_removes_both

use std::path::{Path, PathBuf};

use super::*;

pub(crate) fn scratch(tag: &str) -> PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-imatrix-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn paths_in(dir: &Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

#[test]
fn path_of_refuses_every_name_that_leaves_the_folder() {
    let home = scratch("names");
    let paths = paths_in(&home);
    // files that DO exist outside the folder or with a wrong suffix: a check that only looks for the file would let them through
    std::fs::write(home.join("outside.imatrix.gguf"), b"x").unwrap();
    std::fs::write(dir(&paths).join("model.gguf"), b"x").unwrap();
    std::fs::write(dir(&paths).join("ok.imatrix.gguf"), b"x").unwrap();
    for bad in [
        "../outside.imatrix.gguf",
        "..\\outside.imatrix.gguf",
        "sub/ok.imatrix.gguf",
        "sub\\ok.imatrix.gguf",
        "C:ok.imatrix.gguf",
        "ok..imatrix.gguf",
        "model.gguf",
        ".imatrix.gguf",
        "",
        " ok.imatrix.gguf",
        "ok.imatrix.gguf ",
        "ok\0.imatrix.gguf",
        "ok.imatrix.gguf.part",
        "ok.imatrix.gguf.meta.json",
    ] {
        let e = path_of(&paths, bad).expect_err(bad);
        assert_eq!(code(&e), "err_imatrix_name", "{bad:?}: {e}");
    }
    assert!(path_of(&paths, "ok.imatrix.gguf").unwrap().ends_with("ok.imatrix.gguf"));
    assert_eq!(path_of(&paths, "gone.imatrix.gguf").map_err(|e| code(&e)), Err("err_imatrix_missing".to_string()));
    // the one that is accepted is inside the folder
    assert_eq!(path_of(&paths, "ok.imatrix.gguf").unwrap().parent().unwrap(), dir(&paths));
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn list_reads_the_records_and_delete_removes_both() {
    let home = scratch("list");
    let paths = paths_in(&home);
    let d = dir(&paths);
    assert!(list(&paths).is_empty(), "an empty folder is an empty list");
    std::fs::write(d.join("a.imatrix.gguf"), vec![1u8; 100]).unwrap();
    std::fs::write(meta_path(&d.join("a.imatrix.gguf")), r#"{"model":"m.gguf","chunks":12,"dataset":"Buriti calibration text","ctx":512,"tokens":6144,"created":200}"#).unwrap();
    std::fs::write(d.join("b.imatrix.gguf"), vec![2u8; 30]).unwrap(); // put there by hand: no record
    std::fs::write(meta_path(&d.join("b.imatrix.gguf")), "not json at all").unwrap();
    std::fs::write(d.join("c.imatrix.gguf.part"), b"half").unwrap(); // leftover of a crash
    std::fs::write(d.join("notes.txt"), b"x").unwrap();
    std::fs::create_dir_all(d.join("dir.imatrix.gguf")).unwrap(); // a folder with the suffix is not a matrix
    let items = list(&paths);
    assert_eq!(items.len(), 2, "{items:?}");
    let a = items.iter().find(|i| i.name == "a.imatrix.gguf").expect("a");
    assert_eq!((a.model.as_str(), a.bytes, a.chunks, a.dataset.as_str(), a.created), ("m.gguf", 100, 12, "Buriti calibration text", 200));
    let b = items.iter().find(|i| i.name == "b.imatrix.gguf").expect("b");
    assert_eq!((b.model.as_str(), b.bytes, b.chunks, b.dataset.as_str()), ("", 30, 0, ""));
    assert!(b.created > 0, "the time of the file stands in for the missing record");
    // newest first: a says 200; b has no usable record, so the modification time of its file (now) stands in
    assert_eq!(items[0].name, "b.imatrix.gguf");
    assert_eq!(items[1].name, "a.imatrix.gguf");

    // delete: both files go, the others stay
    delete(&paths, "a.imatrix.gguf").unwrap();
    assert!(!d.join("a.imatrix.gguf").exists());
    assert!(!meta_path(&d.join("a.imatrix.gguf")).exists(), "the record is deleted with the matrix");
    assert!(d.join("b.imatrix.gguf").exists() && d.join("notes.txt").exists() && d.join("c.imatrix.gguf.part").exists());
    assert_eq!(delete(&paths, "a.imatrix.gguf").map_err(|e| code(&e)), Err("err_imatrix_missing".to_string()));
    assert_eq!(delete(&paths, "../x.imatrix.gguf").map_err(|e| code(&e)), Err("err_imatrix_name".to_string()));
    assert_eq!(list(&paths).len(), 1);
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn write_meta_is_what_list_reads() {
    let home = scratch("meta");
    let paths = paths_in(&home);
    let m = dir(&paths).join("tiny.imatrix.gguf");
    std::fs::write(&m, b"matrix").unwrap();
    write_meta(&m, "tiny.gguf", 7, "my text.txt", 256, 1792).unwrap();
    let items = list(&paths);
    assert_eq!(items.len(), 1);
    assert_eq!((items[0].model.as_str(), items[0].chunks, items[0].dataset.as_str(), items[0].bytes), ("tiny.gguf", 7, "my text.txt", 6));
    assert!(items[0].created > 1_700_000_000, "{}", items[0].created);
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn output_names_are_unique_clean_and_valid() {
    let home = scratch("outname");
    let d = home.join("imatrix");
    std::fs::create_dir_all(&d).unwrap();
    assert_eq!(output_name(&d, "Qwen2.5-0.5B-Instruct-Q4_K_M"), "Qwen2.5-0.5B-Instruct-Q4_K_M.imatrix.gguf");
    std::fs::write(d.join("m.imatrix.gguf"), b"x").unwrap();
    assert_eq!(output_name(&d, "m"), "m-2.imatrix.gguf");
    std::fs::write(d.join("m-2.imatrix.gguf.part"), b"x").unwrap(); // a leftover of a crash also takes the number
    assert_eq!(output_name(&d, "m"), "m-3.imatrix.gguf");
    let long = "long".repeat(100);
    for stem in ["a/b\\c:d?e*f", "..", "", "  ", "x..y", "é ü ç", long.as_str()] {
        let n = output_name(&d, stem);
        assert!(valid_name(&n), "{stem:?} -> {n:?}");
        assert!(n.chars().count() <= 200, "{n}");
        assert!(!n.contains('/') && !n.contains('\\') && !n.contains(".."), "{n}");
    }
    assert_eq!(output_name(&d, ".."), "model.imatrix.gguf");
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn the_calibration_text_is_what_the_contract_says() {
    // the program uses the text with LF line ends whatever the checkout did to the file (see run::read_text)
    let (t, _) = super::run::read_text(None).unwrap();
    let t = t.as_str();
    assert!((20_000..60_000).contains(&t.len()), "{} bytes", t.len());
    assert!(!t.contains('\r'), "LF only");
    // English, Portuguese and Spanish prose, code, JSON, a table
    for needle in ["The delta begins", "O rio Tocantins", "La biblioteca del pueblo", "```rust", "```python", "```json", "| Body", "SELECT", "ñ", "ç", "ã"] {
        assert!(t.contains(needle), "missing {needle:?}");
    }
    assert!(t.lines().count() > 300);
}

#[test]
fn the_defaults_are_inside_the_limits() {
    assert!((1..=MAX_CHUNKS).contains(&DEFAULT_CHUNKS));
    assert!((MIN_CTX..=MAX_CTX).contains(&DEFAULT_CTX));
    assert_eq!((DEFAULT_CHUNKS, DEFAULT_CTX, MAX_CHUNKS, MIN_CTX, MAX_CTX), (40, 512, 400, 64, 2048), "the contract of the round");
}
