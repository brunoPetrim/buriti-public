//! A24 (item 12): the three small English BERT embedders are pinned (sizes, hashes, urls, licences, flags), they run in the own
//! engine as verified (`native: true`, compared with llama.cpp on 2026-12-19), have a memory-check row, and the battery
//! ("Nos ajude") does not offer them (it only offers chat models). Planted defects of the TEST data path:
//! `BURITI_PLANT_A24_WPMCAT=<n>` (read only under `cfg(test)`): 1 flips a hash digit, 2 changes a size, 3 turns `native` off,
//! 4 turns `non_commercial` on, 5 changes the licence of one row.

use super::*;

fn plant() -> u8 {
    std::env::var("BURITI_PLANT_A24_WPMCAT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[test]
fn the_wordpiece_embedders_are_pinned_and_native() {
    // (id, file, size, sha256, licence, params)
    let rows = [
        ("bge-small-en-v1.5", "bge-small-en-v1.5-q8_0.gguf", 36_806_944u64, "ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514", "MIT", "0.03B"),
        ("all-minilm-l6-v2", "all-MiniLM-L6-v2-Q8_0.gguf", 25_008_064, "263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed", "Apache 2.0", "0.02B"),
        ("mxbai-embed-large-v1", "mxbai-embed-large-v1.Q8_0.gguf", 358_235_712, "bcdebca12aa16c0e51d166d97e4776efd46f905952b0c9acb968976eba2619f3", "Apache 2.0", "0.34B"),
    ];
    for (id, file, size, sha, licence, params) in rows {
        let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
        let (mut e_sha, mut e_size, mut e_native, mut e_noncom, mut e_lic) = (e.sha256.to_string(), e.size, e.native, e.non_commercial, e.license);
        match (plant(), id) {
            (1, "bge-small-en-v1.5") => e_sha = format!("0{}", &e_sha[1..]),
            (2, "all-minilm-l6-v2") => e_size += 1,
            (3, "mxbai-embed-large-v1") => e_native = false,
            (4, "all-minilm-l6-v2") => e_noncom = true,
            (5, "bge-small-en-v1.5") => e_lic = "CC BY-NC 4.0",
            _ => {}
        }
        assert_eq!((e.file, e_size, e_sha.as_str(), e_lic, e.params), (file, size, sha, licence, params), "{id}");
        assert!(e.url.starts_with("https://huggingface.co/") && e.url.ends_with(file) && e.url.contains("/resolve/main/"), "{id}: url");
        assert!(e.embedding && !e.rerank && !e.thinking && !e.coding && !e.translation && !e_noncom && e.english_best, "{id}: flags");
        assert!(e_native, "{id}: compared with llama.cpp on 2026-12-19");
        assert_eq!(native_state(e), "verified", "{id}");
        assert!(!NATIVE_EXPERIMENTAL.contains(&id), "{id}: verified and experimental at once");
        assert!(own_engine_tries(e), "{id}");
        assert!(crate::fit_data::row_for(id).is_some(), "{id}: memory-check row");
        assert!(crate::native::model::encoder::enabled_for(e.file), "{id}: the own encoder runs it");
        assert!(!crate::helpme::plan::offerable(e, 16_384), "{id}: the battery offers chat models only");
    }
}
