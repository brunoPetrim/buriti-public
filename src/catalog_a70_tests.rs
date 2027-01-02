//! a70 (ROADMAP 144 to 147): the four rows of 2026-12-28. The sizes and hashes are the X-Linked-Size and X-Linked-ETag headers of the Hugging Face hub
//! that day. Qwen3 4B 2507 left the experimental list the same day, after the comparison with llama.cpp.
use super::*;

/// (id, repository, size, sha256, minimum memory, layers and KV heads of the header)
const ROWS: &[(&str, &str, u64, &str, u32, u32, u64)] = &[
    ("qwen3-4b-2507", "unsloth/Qwen3-4B-Instruct-2507-GGUF", 2_497_281_120, "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597", 6, 36, 36 * 2 * 8 * 128),
    ("gemma4-e2b-qat", "google/gemma-4-E2B-it-qat-q4_0-gguf", 3_349_516_256, "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634", 6, 35, 3072),
    ("qwen3vl-4b", "Qwen/Qwen3-VL-4B-Instruct-GGUF", 2_497_281_664, "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a", 6, 36, 36 * 2 * 8 * 128),
    ("hy-mt3-1.8b", "tencent/Hy-MT3-1.8B-GGUF", 1_348_432_160, "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942", 3, 32, 32 * 2 * 4 * 128),
];

#[test]
fn a70_rows_are_what_the_hub_said() {
    for (id, repo, size, sha, ram, layers, kv_full) in ROWS {
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        assert_eq!((e.size, e.sha256, e.min_ram_gb), (*size, *sha, *ram), "{id}");
        assert_eq!(e.url, format!("https://huggingface.co/{repo}/resolve/main/{}", e.file), "{id}");
        // the 2507 passed the whole comparison (D531); Hy-MT3 left the experimental list on 2026-12-31 by the owner's word (same tokens and
        // chat prompt as llama.cpp, same first choice on 6 of 6 texts; its text still says nobody judged a translation); of the others the
        // pictures were not judged
        let proven = *id == "qwen3-4b-2507" || *id == "hy-mt3-1.8b";
        assert_eq!((e.native, native_state(e)), (proven, if proven { "verified" } else { "experimental" }), "{id}");
        assert_eq!(e.desc.contains("EXPERIMENTAL"), !proven, "{id}: the text says so");
        assert!(e.license == "Apache 2.0" && !e.non_commercial && e.thinking == (*id == "gemma4-e2b-qat") && !e.coding && !e.embedding && !e.rerank && !e.decision, "{id}");
        assert!(e.size < 5_000_000_000 && u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        assert!(parts_for(id).is_none(), "{id}");
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no layout row"));
        assert_eq!((a.layers, a.kv_full), (*layers, *kv_full), "{id}");
    }
}

/// Ternary Bonsai 2 (ROADMAP 148): the pack upstream llama.cpp can run too, with the memory plan of the Qwen3.5 of the same size.
#[test]
fn a70_the_bonsai_2_rows_are_the_q2_0_packs() {
    for (id, size, sha, base) in [
        ("ternary-bonsai-2-2b", 546_689_504u64, "c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650", "qwen3.5-2b"),
        ("ternary-bonsai-2-9b", 2_556_640_128, "1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d", "qwen3.5-9b"),
    ] {
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        assert_eq!((e.size, e.sha256), (size, sha), "{id}");
        assert!(e.file.ends_with("-Q2_0.gguf") && e.url.starts_with("https://huggingface.co/prism-ml/") && e.url.ends_with(e.file), "{id}");
        assert!(e.native && native_state(e) == "verified" && e.desc.contains("Checked against llama.cpp"), "{id}");
        assert!(e.thinking && e.license == "Apache 2.0" && !e.non_commercial && mmproj_for(id).is_none(), "{id}");
        assert!(crate::helpme::plan::battery_candidate(e, 16384), "{id}: people can test it from the Help us page");
        let (a, b) = (crate::fit_data::row_for(id).unwrap(), crate::fit_data::row_for(base).unwrap());
        assert_eq!((a.layers, a.kv_full, a.state_bytes), (b.layers, b.kv_full, b.state_bytes), "{id}");
    }
}

#[test]
fn a70_the_projectors_and_the_flags_of_each_kind() {
    let g = mmproj_for("gemma4-e2b-qat").expect("pictures and audio");
    assert_eq!((g.size, g.sha256), (986_833_664, "021059cce659fe7f9170d5599761d7bbaf644b798dab9503aca30dc43e6beb14"));
    assert!(g.hears_audio() && g.audio_languages.is_empty() && g.url.starts_with("https://huggingface.co/google/"));
    let v = mmproj_for("qwen3vl-4b").expect("pictures");
    assert_eq!((v.size, v.sha256), (453_974_304, "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d"));
    assert!(!v.hears_audio());
    for id in ["qwen3-4b-2507", "hy-mt3-1.8b"] {
        assert!(mmproj_for(id).is_none(), "{id}");
        assert!(crate::helpme::plan::battery_candidate(find(id).unwrap(), 4096), "{id}: people can test it from the Help us page");
    }
    let hy = find("hy-mt3-1.8b").unwrap();
    assert!(hy.translation && ["qwen3-4b-2507", "gemma4-e2b-qat", "qwen3vl-4b"].iter().all(|id| !find(id).unwrap().translation));
    // the same Gemma as the other file: the memory plan must not differ
    let (a, b) = (crate::fit_data::row_for("gemma4-e2b").unwrap(), crate::fit_data::row_for("gemma4-e2b-qat").unwrap());
    assert_eq!((a.layers, a.kv_full, a.kv_local, a.window), (b.layers, b.kv_full, b.kv_local, b.window));
}

/// The text of Hy-MT3 names the languages of the interface it does not have, and nothing more than the table says.
#[test]
fn a70_the_text_of_hy_mt3_names_what_it_does_not_have() {
    let e = find("hy-mt3-1.8b").unwrap();
    for (code, name) in [("yo", "Yoruba"), ("om", "Oromo"), ("ha", "Hausa"), ("zu", "Zulu"), ("ig", "Igbo"), ("sn", "Shona"), ("pap", "Papiamento")] {
        assert!(e.desc.contains(name), "{name}");
        assert!(crate::translate_hymt::prompt("auto", code, "x").is_err(), "{code}");
    }
    assert_eq!(e.langs, "102");
}
