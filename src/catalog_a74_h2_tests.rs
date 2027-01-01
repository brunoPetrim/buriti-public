//! a74 (ROADMAP 171): the row of Aion 1.0 Instruct 2.3B (experimental on the own engine). The row of the Domyn Edge 4B preview was taken out on
//! 2026-12-31 (owner: wait for the finished model); what stays of it is the reading of the header of a file a person points to. The
//! sizes and hashes are those of the Hugging Face API (`?blobs=true`, the LFS oid) on 2026-12-30 and the layouts were read from the header of each
//! GGUF file by range requests. No file was downloaded or run.
use super::*;

/// `BURITI_PLANT_A74_H2ROWS=<n>`: 1 a changed hash digit, 2 the Aion row marked as verified, 3 the Aion text does not say EXPERIMENTAL, 4 Aion is not
/// offered by the Help us list, 5 the Domyn layout (read from a header) without its sliding layers.
fn plant() -> u8 {
    std::env::var("BURITI_PLANT_A74_H2ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// (id, repository, size, sha256, minimum memory, licence, own-engine state, layers, K+V elements per token of the full and of the sliding layers, window)
type Row = (&'static str, &'static str, u64, &'static str, u32, &'static str, &'static str, u32, u64, u64, u32);
const ROWS: &[Row] = &[
    ("aion-1.0-2.3b", "Xylolabs/Aion-1.0-Instruct-2.3B-GGUF", 1_573_133_888, "4bb0c30555404517bd96e5f22ea758adf8e09a4fe02fc69a22b88de563353a97", 4, "MIT", "verified", 28, 28 * 2 * 8 * 128, 0, 0),
];

#[test]
fn a74_h2_rows_are_what_the_hub_said() {
    for (id, repo, size, sha, ram, license, state, layers, kv_full, kv_local, window) in ROWS {
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        let hash = if plant() == 1 { e.sha256.replacen(&e.sha256[..1], "x", 1) } else { e.sha256.to_string() };
        assert_eq!((e.size, hash.as_str(), e.min_ram_gb), (*size, *sha, *ram), "{id}");
        assert_eq!(e.url, format!("https://huggingface.co/{repo}/resolve/main/{}", e.file), "{id}");
        assert_eq!(e.license, *license, "{id}");
        // Aion left the experimental list on 2026-12-31 (owner): its Q8_0 file agrees with llama.cpp inside the usual range
        assert!(e.native, "{id}: compared with llama.cpp on the real file");
        assert!(!e.non_commercial && !e.embedding && !e.rerank && !e.translation && !e.decision && !e.coding, "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size && parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}");
        let found = if plant() == 2 && *id == "aion-1.0-2.3b" {
            "experimental"
        } else {
            native_state(e)
        };
        assert_eq!(found, *state, "{id}");
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no layout row"));
        assert_eq!((a.layers, a.kv_full, a.kv_local, a.window), (*layers, *kv_full, *kv_local, *window), "{id}");
    }
}

/// What a person reads: the Aion text says what was checked and who converted the file. The Domyn Edge preview has no row.
#[test]
fn a74_h2_rows_the_texts_say_what_was_not_done() {
    let aion = find("aion-1.0-2.3b").unwrap();
    assert!(aion.desc.contains(if plant() == 3 { "EXPERIMENTAL" } else { "checked against llama.cpp on the real file" }) && !aion.desc.contains("EXPERIMENTAL") && aion.desc.contains("Xylolabs") && aion.desc.contains("MIT"));
    assert!(!aion.thinking && aion.english_best && aion.ctx_k == 32 && aion.langs == "8" && aion.provider == "Microsoft");
    assert!(find("domyn-edge-4b").is_none(), "the preview row was taken out on 2026-12-31");
}

/// Aion can be tried from the Help us page on a small computer.
#[test]
fn a74_h2_rows_the_help_us_list_offers_aion_only() {
    let offered = plant() != 4 && crate::helpme::plan::battery_candidate(find("aion-1.0-2.3b").unwrap(), 4096);
    assert!(offered);
    assert!(own_engine_tries(find("aion-1.0-2.3b").unwrap()));
}

/// The memory check of an installed Domyn Edge file: the sliding layers have their own head size (`key_length_swa`) and a window, as the header of
/// the published file says (here 4 layers instead of 36).
#[test]
fn a74_h2_rows_the_domyn_header_gives_two_head_sizes() {
    use crate::native::gguf::{Gguf, Value};
    let mut meta = std::collections::HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S("domynedge".into()));
    for (k, v) in [
        ("block_count", 4u64),
        ("context_length", 262_144),
        ("embedding_length", 2560),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 8),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.key_length_swa", 64),
        ("attention.value_length_swa", 64),
        ("attention.sliding_window", 1025),
    ] {
        meta.insert(format!("domynedge.{k}"), Value::U(v));
    }
    let kinds = [false, true, true, false];
    for k in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
        meta.insert(format!("domynedge.{k}"), Value::A(kinds.iter().map(|b| Value::B(*b)).collect()));
    }
    let a = crate::fit::arch_from_gguf(&Gguf::from_parts(meta, Default::default(), Vec::new())).expect("layout");
    let local = if plant() == 5 { 0 } else { a.kv_local };
    assert_eq!((a.layers, a.kv_full, local, a.window, a.ctx_train), (4, 2 * 8 * 512, 2 * 8 * 128, 1025, 262_144));
}
