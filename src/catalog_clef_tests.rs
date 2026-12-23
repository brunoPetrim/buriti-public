//! A40 (D491): the Clef decision-model rows (Cloudflare Clef-Flash 9B in two quantizations, Clef 27B, Clef 2 57B).
//! The rules pinned here: they are DECISION models (not chat, never an embedder, never a reranker), experimental in the own engine and NEVER `native: true`
//! without a real comparison; sizes, URLs and hashes are the ones read from the Hugging Face tree API and headers on 2026-12-22; the text says what they are,
//! that nothing ran on a real file, and that a screening model lowers a risk without removing it.
use super::*;

/// Test-only view of a row. `BURITI_PLANT_A40_CLEFCAT`: 1 = `decision` missing, 2 = promoted to `native`, 3 = a wrong hash, 4 = the "does not remove it" warning dropped,
/// 5 = `embedding` missing (so a chat selector would offer it), 6 = removed from the experimental list, 7 = a projector listed (a download for nothing).
struct Seen {
    e: &'static CatalogEntry,
    decision: bool,
    embedding: bool,
    native: bool,
    sha256: String,
    desc: String,
    listed: bool,
    has_mmproj: bool,
}

fn view(id: &str) -> Seen {
    let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
    let plant = std::env::var("BURITI_PLANT_A40_CLEFCAT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    Seen {
        e,
        decision: e.decision && plant != 1,
        embedding: e.embedding && plant != 5,
        native: e.native || plant == 2,
        sha256: if plant == 3 { format!("0{}", &e.sha256[1..]) } else { e.sha256.to_string() },
        desc: if plant == 4 { e.desc.replace("does not remove it", "") } else { e.desc.to_string() },
        listed: NATIVE_EXPERIMENTAL.contains(&e.id) && plant != 6,
        has_mmproj: mmproj_for(e.id).is_some() || plant == 7,
    }
}

/// (id, file, repository, size, sha256, min_ram_gb, params, released), read from the Hub on 2026-12-22.
const ROWS: [(&str, &str, &str, u64, &str, u32, &str, &str); 4] = [
    ("clef-flash", "Clef-Flash-Q4_K_M.gguf", "Clef-Flash-GGUF", 6_732_781_824, "eef2968c238a80d49d340430f22410ea3db9934ad1c6fdb233a503cbf9a9b54e", 9, "9.1B", "2026-10"),
    ("clef-flash-q8", "Clef-Flash-Q8_0.gguf", "Clef-Flash-GGUF", 9_657_260_288, "25f801e2a27610b0ccc0cb1558d7eda3d7a304e34e2c4a04e3079357ff7d906e", 12, "9.1B", "2026-10"),
    ("clef-27b", "Clef-Q4_K_M.gguf", "Clef-GGUF", 19_540_136_096, "06a819954debafc9664ac6bf3898818185d21d7efe36d0f01009d9958bf6e1fd", 24, "27B", "2026-10"),
    ("clef-2-57b", "Clef-2-Q4_K_M.gguf", "Clef-2-GGUF", 33_014_210_912, "3ec0af46ba4bec685f87e26980a3a3e76504f415673ad13d8318d78de63ea66b", 40, "57B", "2026-12"),
];

#[test]
fn a40_clefcat_rows_are_pinned_to_what_the_hub_said() {
    for (id, file, repo, size, sha, ram, params, released) in ROWS {
        let s = view(id);
        assert_eq!((s.e.file, s.e.size, s.e.min_ram_gb, s.e.params, s.e.released), (file, size, ram, params, released), "{id}");
        assert_eq!(s.sha256, sha, "{id}: the hash read from the Hub");
        assert_eq!(s.e.url, format!("https://huggingface.co/ggml-org/{repo}/resolve/main/{file}"), "{id}");
        assert!(s.sha256.len() == 64 && s.sha256.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "{id}");
        assert!(parts_for(id).is_none(), "{id}: one file");
        // the file must fit in the memory the text asks for
        assert!(u64::from(s.e.min_ram_gb) * 1_000_000_000 > s.e.size, "{id}");
        assert!(s.e.size > 5_000_000_000, "{id}: above the 5 GB limit of the development machine");
    }
}

#[test]
fn a40_clefcat_rows_are_decision_models_experimental_and_never_native() {
    for (id, ..) in ROWS {
        let s = view(id);
        assert!(s.decision, "{id}: a decision model");
        assert!(s.embedding, "{id}: the \"not a chat model\" rules ride on `embedding`");
        assert!(!s.e.rerank, "{id}: not a reranker (the rerank route would list it)");
        assert!(!s.native, "{id}: native: true needs a real comparison, which has not been run");
        assert!(s.listed, "{id}: must be in NATIVE_EXPERIMENTAL so the own engine is tried");
        assert!(!s.e.thinking && !s.e.coding && !s.e.translation, "{id}");
        assert!(!s.e.non_commercial && s.e.license == "Apache 2.0" && s.e.provider == "Cloudflare", "{id}");
        assert!(!s.has_mmproj, "{id}: the projector would be downloaded with the model and nothing reads pictures for it yet");
    }
    for e in CATALOG.iter().filter(|e| e.decision) {
        assert!(ROWS.iter().any(|r| r.0 == e.id), "{}: a decision row that this test does not pin", e.id);
    }
}

#[test]
fn a40_clefcat_texts_say_what_they_are_and_do_not_overclaim() {
    for (id, ..) in ROWS {
        let s = view(id);
        for needle in ["does NOT chat", "probability", "EXPERIMENTAL", "never ran", "does not remove it", "not reproduced", "Apache 2.0", "text only"] {
            assert!(s.desc.contains(needle) || (needle == "never ran" && s.desc.contains("it never ran")), "{id}: the text must say \"{needle}\"");
        }
        assert!(!s.desc.to_lowercase().contains("best") && !s.desc.contains("state of the art"), "{id}: no superlative");
    }
    assert!(view("clef-flash").desc.contains("6.7 GB"), "the size the owner asked to be told");
    assert!(view("clef-2-57b").desc.contains("Qwen4 n-gram architecture"), "the Clef 2 risk");
}

#[test]
fn a40_clefcat_rows_never_become_an_embedder_or_a_chat_model() {
    assert!(crate::search::embedders::entries().all(|e| !e.decision), "the document search lists only real embedders");
    // not offered to a chat swap (`embedding` rows are refused as "not chat")
    for (id, ..) in ROWS {
        assert!(find(id).unwrap().embedding, "{id}");
    }
}

#[test]
fn a40_clefcat_fit_rows_follow_the_layout_of_the_backbones() {
    // Clef-Flash: header of the Q4_K_M file (32 layers, 4 KV heads of 256, an attention layer every 4th one)
    let a = crate::fit_data::row_for("clef-flash").expect("a layout row");
    assert_eq!((a.layers, a.kv_full, a.state_bytes), (32, 8 * 4 * 512, 52_690_944));
    assert_eq!(crate::fit_data::row_for("clef-flash-q8").unwrap().kv_full, a.kv_full);
    let b = crate::fit_data::row_for("clef-27b").expect("a layout row");
    assert_eq!((b.layers, b.kv_full, b.state_bytes), (64, 16 * 4 * 512, 156_893_184));
    let c = crate::fit_data::row_for("clef-2-57b").expect("a layout row");
    assert_eq!((c.layers, c.kv_full, c.moe), (40, 10 * 2 * 512, true));
}
