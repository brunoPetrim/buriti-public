//! A21 (s31): the two big experimental rows that nobody on the development machine can load (Qwen-SEA-LION v5 9B, 5.78 GB; gpt-oss 20B, 12.1 GB).
//! The rule pinned here: they are tried by the own engine (experimental) and are NEVER `native: true` without a real comparison; the text
//! says so; the memory estimate is above the file size so "recommended for your PC" never picks them on a small machine.
use super::*;

/// Test-only view of a row; `BURITI_PLANT_A21_OSS=1` flips `native` (a row wrongly promoted), `=2` drops the experimental wording.
fn view(id: &str) -> (bool, bool, String) {
    let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
    let plant = std::env::var("BURITI_PLANT_A21_OSS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let native = e.native || plant == 1;
    let desc = if plant == 2 { e.desc.to_lowercase().replace("experimental", "") } else { e.desc.to_string() };
    (native, NATIVE_EXPERIMENTAL.contains(&e.id), desc)
}

#[test]
fn big_unrunnable_rows_are_experimental_never_native() {
    for id in ["qwen-sea-lion-v5-9b", "gpt-oss-20b"] {
        let (native, listed, desc) = view(id);
        assert!(!native, "{id}: native: true needs a real comparison with llama.cpp, which has not been run");
        assert!(listed, "{id}: must be in NATIVE_EXPERIMENTAL so the own engine is tried");
        assert!(desc.to_lowercase().contains("experimental"), "{id}: the text must say experimental");
        let e = find(id).unwrap();
        assert_eq!(native_state(e), "experimental", "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}: the memory estimate must exceed the file");
        assert!(e.size > 5_000_000_000, "{id}: above the 5 GB limit of the development machine");
        assert!(e.thinking, "{id}: both reason before answering");
        assert_eq!(e.sha256.len(), 64, "{id}");
    }
    assert!(find("gpt-oss-20b").unwrap().english_best, "gpt-oss states no languages");
    assert!(mmproj_for("qwen-sea-lion-v5-9b").is_none(), "text only");
}
