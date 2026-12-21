//! A21 (item 28, owner decision 2026-12-18): the two Liquid rows of the catalog are pinned (sizes, hashes, urls, flags, languages, the licence note),
//! they are native (never in the experimental list), the memory check has a layout row for each, and the battery ("Nos ajude") offers them.
//! Planted defects of the TEST data path: `BURITI_PLANT_A21_LFMCAT=<n>` (read only under `cfg(test)`, always unset in the program) alters the row the
//! assertions look at: 1 flips a hash digit, 2 changes a size, 3 turns `native` off, 4 changes the language count, 5 changes the url, 6 turns
//! `non_commercial` on, 7 turns the thinking flag around (the Liquid rows disagree on it).

use super::*;

/// What the Liquid texts say about tool calls (changed only after a real tool run per family, ROADMAP item 28 (a)).
const LFM2_TOOLS: &str = "Tool calls work on the own engine, but a model this small often writes them wrong, and a wrong call comes back as plain text.";
const LFM3_TOOLS: &str = "Tool calls work on the own engine, but a model this small often writes them wrong, and a wrong call comes back as plain text.";

fn plant() -> u8 {
    std::env::var("BURITI_PLANT_A21_LFMCAT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// The row as the assertions see it (a copy; the planted defect, if any, is applied here).
struct Seen {
    e: &'static CatalogEntry,
    sha256: String,
    size: u64,
    native: bool,
    langs: &'static str,
    url: String,
    non_commercial: bool,
    thinking: bool,
}

fn seen(id: &str) -> Seen {
    let e = find(id).unwrap_or_else(|| panic!("{id} missing from the catalog"));
    let mut s = Seen { e, sha256: e.sha256.to_string(), size: e.size, native: e.native, langs: e.langs, url: e.url.to_string(), non_commercial: e.non_commercial, thinking: e.thinking };
    match plant() {
        1 => s.sha256 = format!("0{}", &s.sha256[1..]),
        2 => s.size += 1,
        3 => s.native = false,
        4 => s.langs = "9",
        5 => s.url = s.url.replace("/resolve/main/", "/resolve/dev/"),
        6 => s.non_commercial = true,
        7 => s.thinking = !s.thinking,
        _ => {}
    }
    s
}

#[test]
fn a21_liquid_rows_are_pinned() {
    // (id, file, size, sha256, min_ram, ctx_k, langs, params, released, thinking, language names the card lists)
    let rows: [(&str, &str, u64, &str, u32, u32, &str, &str, &str, bool, &[&str]); 2] = [
        (
            "lfm2.5-1.2b",
            "LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
            730_895_168,
            "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
            2,
            32,
            "8",
            "1.2B",
            "2026-01",
            false,
            &["English", "Arabic", "Chinese", "French", "German", "Japanese", "Korean", "Spanish"],
        ),
        (
            "lfm3-1.7b",
            "LFM3-1.7B-Q4_K_M.gguf",
            1_099_627_808,
            "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
            3,
            256,
            "16",
            "1.7B",
            "2026-10",
            true,
            &["English", "Arabic", "Chinese", "French", "German", "Italian", "Japanese", "Korean", "Portuguese", "Spanish", "Vietnamese", "Thai", "Indonesian", "Hindi", "Russian", "Polish"],
        ),
    ];
    for (id, file, size, sha, min_ram, ctx_k, langs, params, released, thinking, names) in rows {
        let s = seen(id);
        let e = s.e;
        assert_eq!((e.file, s.size, s.sha256.as_str()), (file, size, sha), "{id}");
        assert_eq!(s.url, format!("https://huggingface.co/LiquidAI/{}-GGUF/resolve/main/{file}", file.trim_end_matches("-Q4_K_M.gguf")), "{id}");
        assert_eq!((e.min_ram_gb, e.ctx_k, s.langs, e.params, e.released, e.provider), (min_ram, ctx_k, langs, params, released, "Liquid AI"), "{id}");
        assert!(s.native && native_state(e) == "verified" && !NATIVE_EXPERIMENTAL.contains(&id), "{id}: native, not experimental");
        assert!(!s.non_commercial, "{id}: the licence allows commercial use below the revenue cap, so the research-only flag stays off");
        assert_eq!(s.thinking, thinking, "{id}");
        assert!(!e.coding && !e.embedding && !e.rerank && !e.translation && !e.english_best, "{id}");
        // the licence note is honest: the chip names the cap and the text says what it means
        assert!(e.license.starts_with("LFM Open License v1.0") && e.license.contains("USD 10M"), "{id}");
        assert!(e.desc.contains("USD 10 million") && e.desc.contains("annual revenue"), "{id}: the revenue limit is in the text");
        assert!(e.desc.contains(if id.starts_with("lfm3") { LFM3_TOOLS } else { LFM2_TOOLS }), "{id}: what the text says about tool calls");
        for l in names {
            assert!(e.desc.contains(l), "{id}: language {l} of the card");
        }
        assert!(hex(&s.sha256), "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        assert!(parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}: one plain file");
        // below the 'Nos ajude' cut (2.7 GB): selectable in the battery, and always offered (recent)
        assert!(e.size < crate::helpme::plan::DOWNLOAD_MAX_BYTES, "{id}");
        assert!(crate::helpme::plan::is_recent(e) && crate::helpme::plan::offerable(e, 4096), "{id}: offered in the battery");
        // the memory check knows the layout (hybrid: conv layers keep a state, only the attention layers a cache)
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no fit_data row"));
        assert!(a.state_bytes > 0 && a.kv_full > 0, "{id}");
    }
    // the layout numbers read from the real headers (s28/s30): 6 x 8 x (64 + 64) and 11 x 4 x (128 + 128) elements, 10 x 2048 x 2 x 4 and 13 x 2048 x 6 x 4 bytes of state
    let a = crate::fit_data::row_for("lfm2.5-1.2b").unwrap();
    assert_eq!((a.name.as_str(), a.layers, a.kv_full, a.state_bytes, a.ctx_train), ("lfm2", 16, 6 * 8 * 128, 10 * 2048 * 2 * 4, 128_000));
    let a = crate::fit_data::row_for("lfm3-1.7b").unwrap();
    // A24: the 5 sliding layers keep a buffer of window + chunk rows, so the row splits the 11 attention layers into 6 global and 5 sliding ones
    assert_eq!((a.name.as_str(), a.layers, a.kv_full, a.kv_local, a.window, a.state_bytes, a.ctx_train), ("lfm3", 24, 6 * 4 * 256, 5 * 4 * 256, 256, 13 * 2048 * 6 * 4, 262_144));
}

fn hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A24 (item 28): the Q8_0 siblings of the two Liquid rows. `BURITI_PLANT_A24_LFMQ8=<n>` (test only): 1 flips a hash digit, 2 changes a size,
/// 3 makes the Q8 row not native, 4 points the url at the Q4_K_M file, 5 drops the layout row, 6 makes the Q8 row smaller than the Q4 one.
fn plant_q8() -> u8 {
    std::env::var("BURITI_PLANT_A24_LFMQ8").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[test]
fn a24_liquid_q8_rows_are_pinned() {
    // (q8 id, q4 id, file, size, sha256 (Hub API, LFS oid), min_ram)
    let rows = [
        ("lfm2.5-1.2b-q8", "lfm2.5-1.2b", "LFM2.5-1.2B-Instruct-Q8_0.gguf", 1_246_253_888u64, "f6b981dcb86917fa463f78a362320bd5e2dc45445df147287eedb85e5a30d26a", 3u32),
        ("lfm3-1.7b-q8", "lfm3-1.7b", "LFM3-1.7B-Q8_0.gguf", 1_846_238_496u64, "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6", 4u32),
    ];
    for (id, q4, file, size, sha, ram) in rows {
        let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
        let b = find(q4).unwrap();
        let mut s = (e.size, e.sha256.to_string(), e.native, e.url.to_string());
        match plant_q8() {
            1 => s.1 = format!("0{}", &s.1[1..]),
            2 => s.0 += 1,
            3 => s.2 = false,
            4 => s.3 = b.url.to_string(),
            6 => s.0 = b.size - 1,
            _ => {}
        }
        assert_eq!((e.file, s.0, s.1.as_str(), e.min_ram_gb), (file, size, sha, ram), "{id}");
        assert!(s.0 > b.size, "{id}: 8 bits is a bigger file than the 4-bit one");
        assert_eq!(s.3, format!("https://huggingface.co/LiquidAI/{}-GGUF/resolve/main/{file}", file.trim_end_matches("-Q8_0.gguf")), "{id}");
        assert!(s.2 && native_state(e) == "verified" && !NATIVE_EXPERIMENTAL.contains(&id), "{id}: native, not experimental");
        assert!(hex(&s.1) && u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        // everything but the file is the sibling's: provider, date, languages, thinking, licence note, tools remark, no research-only flag
        assert_eq!((e.provider, e.released, e.params, e.ctx_k, e.langs, e.thinking, e.license), (b.provider, b.released, b.params, b.ctx_k, b.langs, b.thinking, b.license), "{id}");
        assert!(!e.non_commercial && !e.coding && !e.embedding && !e.rerank && !e.translation, "{id}");
        assert!(e.name.contains("Q8_0") && e.desc.contains("8-bit") && e.desc.contains("USD 10 million"), "{id}");
        assert!(e.desc.contains(if id.starts_with("lfm3") { LFM3_TOOLS } else { LFM2_TOOLS }), "{id}");
        assert!(parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}");
        assert!(e.size < crate::helpme::plan::DOWNLOAD_MAX_BYTES, "{id}: selectable in the battery");
        let a = if plant_q8() == 5 { None } else { crate::fit_data::row_for(id) };
        let a = a.unwrap_or_else(|| panic!("{id}: no fit_data row"));
        let a4 = crate::fit_data::row_for(q4).unwrap();
        assert_eq!((a.name.as_str(), a.layers, a.kv_full, a.kv_local, a.window, a.state_bytes, a.ctx_train), (a4.name.as_str(), a4.layers, a4.kv_full, a4.kv_local, a4.window, a4.state_bytes, a4.ctx_train), "{id}");
    }
}

/// A35 (item 99): the LFM2-MoE rows are EXPERIMENTAL (not native, listed in NATIVE_EXPERIMENTAL), pinned (sizes and hashes read from the Hub API), they carry the
/// licence limit like the other Liquid rows and have a layout row for the memory check. `BURITI_PLANT_A35_LFMMOECAT=<n>` (test only): 1 flips a hash digit,
/// 2 changes a size, 3 makes a row native, 4 drops it from the experimental list (checked by the state), 5 changes the licence string, 6 drops the layout row.
fn plant_moe() -> u8 {
    std::env::var("BURITI_PLANT_A35_LFMMOECAT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[test]
fn a35_lfm2moe_rows_are_pinned_and_experimental() {
    // (id, file, size, sha256 (Hub API, LFS oid), min_ram, ctx_k, langs, layers, kv_layers, state_bytes, ctx_train)
    let rows = [
        ("lfm2-8b-a1b", "LFM2-8B-A1B-Q4_K_M.gguf", 5_044_779_712u64, "d2185b22630fc68043dac7182f12e86e5ad14990229a90b6c9ad3f4421ddaf82", 10u32, 128u32, "8", 24u32, 6u32, 294_912u64, 128_000u32),
        ("lfm2.5-8b-a1b", "LFM2.5-8B-A1B-Q4_K_M.gguf", 5_155_564_768, "4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0", 10, 128, "8", 24, 6, 294_912, 128_000),
        ("lfm2.5-24b-a2b", "LFM2.5-24B-A2B-Q4_K_M.gguf", 14_526_258_464, "d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d", 20, 128, "10", 40, 10, 491_520, 131_072),
    ];
    for (id, file, size, sha, ram, ctx_k, langs, layers, kv_layers, state, ctx_train) in rows {
        let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
        let mut s = (e.size, e.sha256.to_string(), e.native, e.license);
        match plant_moe() {
            1 => s.1 = format!("0{}", &s.1[1..]),
            2 => s.0 += 1,
            3 => s.2 = true,
            5 => s.3 = "Apache 2.0",
            _ => {}
        }
        assert_eq!((e.file, s.0, s.1.as_str(), e.min_ram_gb, e.ctx_k, e.langs), (file, size, sha, ram, ctx_k, langs), "{id}");
        assert!(hex(&s.1), "{id}");
        assert_eq!(e.url, format!("https://huggingface.co/LiquidAI/{}-GGUF/resolve/main/{file}", file.trim_end_matches("-Q4_K_M.gguf")), "{id}");
        assert!(!s.2 && native_state(e) == "experimental" && NATIVE_EXPERIMENTAL.contains(&id), "{id}: experimental, not native");
        assert!(e.desc.starts_with("EXPERIMENTAL on the own engine") && e.desc.contains("never ran on this real file"), "{id}");
        assert!(e.desc.contains("USD 10 million"), "{id}: the licence limit is in the text");
        assert_eq!(s.3, "LFM Open License v1.0 (USD 10M revenue cap)", "{id}");
        assert!(!e.non_commercial && !e.coding && !e.embedding && !e.rerank && !e.translation && e.provider == "Liquid AI", "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size + 4_000_000_000, "{id}: RAM for the file plus the work memory");
        assert!(parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}");
        // a file above the 'Nos ajude' cut is not offered there
        assert!(e.size > 2_500_000_000, "{id}");
        let a = if plant_moe() == 6 { None } else { crate::fit_data::row_for(id) };
        let a = a.unwrap_or_else(|| panic!("{id}: no fit_data row"));
        assert_eq!((a.name.as_str(), a.layers, a.state_bytes, a.ctx_train), ("lfm2moe", layers, state, ctx_train), "{id}");
        assert_eq!(layers - kv_layers, (state / (2048 * 2 * 4)) as u32, "{id}: one conv layer keeps 2048 x 2 taps x 4 bytes");
    }
    // the two 8B files are the same family: the 8B-A1B Q4_K_M is the smaller one
    assert!(find("lfm2-8b-a1b").unwrap().size < find("lfm2.5-8b-a1b").unwrap().size);
}
