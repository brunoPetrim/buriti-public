//! a71: three GGUF rows and the MLX rows of architectures the engine already runs. The sizes and hashes are the X-Linked-Size and X-Linked-ETag
//! headers of the Hugging Face hub on 2026-12-28 and the layouts were read from the header of each GGUF file. No file was run: every row is
//! experimental or carries the "nobody ran it yet" note.
use super::*;

/// `BURITI_PLANT_A71_CATROWS=<n>`: 1 a changed hash digit, 2 a row marked as verified, 3 the text does not say EXPERIMENTAL, 4 the big model is
/// offered as if it fitted a small computer, 5 the Gemma row without its sliding layers, 6 an MLX row without the note, 7 an MLX row that is
/// planned with the layout of another model.
fn plant() -> u8 {
    std::env::var("BURITI_PLANT_A71_CATROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// (id, repository, size, sha256, minimum memory, licence, layers, KV elements per token of the full layers and of the sliding layers)
type Row = (&'static str, &'static str, u64, &'static str, u32, &'static str, u32, u64, u64);
const ROWS: &[Row] = &[
    ("granite-4.2-8b", "ibm-granite/granite-4.2-8b-GGUF", 5_347_917_952, "16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311", 8, "Apache 2.0", 40, 40 * 2 * 8 * 128, 0),
    ("gemma3-270m", "ggml-org/gemma-3-270m-it-GGUF", 291_545_600, "0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3", 1, "Gemma Terms of Use", 18, 3 * 2 * 256, 15 * 2 * 256),
    ("mistral-small-4-119b-iq1m", "unsloth/Mistral-Small-4-119B-2603-GGUF", 32_306_941_632, "40fcdee4869110938638c6b8bac253f442b196518d4623f4afdf4b885cd961c7", 36, "Apache 2.0", 36, 36 * (256 + 64), 0),
    ("nemotron-3-nano-4b", "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF", 2_837_072_864, "be5d9a656a51922f24f1f09a759cebb694e1f5d9728bf0ef9f8c972c5a0b5ef2", 5, "NVIDIA Nemotron Open Model License", 42, 4 * 2 * 8 * 128, 0),
    ("sea-lion-v5-e2b", "aisingapore/Gemma-SEA-LION-v5-E2B-GGUF", 3_427_875_808, "f526c36f5df7733c3bc346ba19ca2b25c6a5d34bb972a8e200699d45504fd76e", 4, "MIT", 35, 3 * 2 * 512, 12 * 2 * 256),
];

#[test]
fn a71_catrows_are_what_the_hub_said() {
    for (id, repo, size, sha, ram, license, layers, kv_full, kv_local) in ROWS {
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        let hash = if plant() == 1 { e.sha256.replacen(&e.sha256[..1], "x", 1) } else { e.sha256.to_string() };
        assert_eq!((e.size, hash.as_str(), e.min_ram_gb), (*size, *sha, *ram), "{id}");
        assert_eq!(e.url, format!("https://huggingface.co/{repo}/resolve/main/{}", e.file), "{id}");
        assert_eq!(e.license, *license, "{id}");
        // Nemotron 3 Nano 4B left the experimental list on 2026-12-31 (owner): compared with llama.cpp on the real file, largest difference 0.234
        let proved = *id == "nemotron-3-nano-4b";
        let state = if plant() == 2 { if proved { "experimental" } else { "verified" } } else { native_state(e) };
        assert_eq!((e.native, state), if proved { (true, "verified") } else { (false, "experimental") }, "{id}: the state the runs allow");
        let word = if proved { "checked against llama.cpp on the real file" } else { "EXPERIMENTAL" };
        assert!(e.desc.contains(if plant() == 3 { "VERIFIED" } else { word }), "{id}: the text says so");
        assert!(proved != e.desc.contains("EXPERIMENTAL"), "{id}: only an experimental row says EXPERIMENTAL");
        assert!(!e.non_commercial && !e.embedding && !e.rerank && !e.translation && !e.decision, "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size && parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}");
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no layout row"));
        let local = if plant() == 5 { 0 } else { a.kv_local };
        assert_eq!((a.layers, a.kv_full, local), (*layers, *kv_full, *kv_local), "{id}");
    }
}

/// The two small ones can be tried from the Help us page; the 32 GB one is never offered to a common computer.
#[test]
fn a71_catrows_the_help_us_list_offers_the_ones_that_fit() {
    assert!(crate::helpme::plan::battery_candidate(find("gemma3-270m").unwrap(), 4096));
    assert!(crate::helpme::plan::battery_candidate(find("granite-4.2-8b").unwrap(), 32768));
    let big = find("mistral-small-4-119b-iq1m").unwrap();
    let offered = plant() == 4 || crate::helpme::plan::battery_candidate(big, 16384);
    assert!(!offered && big.desc.starts_with("LARGE"));
}

/// The MLX rows of this round: the note says that nobody ran them, and the memory plan is the one of the same model in GGUF.
#[test]
fn a71_catrows_the_mlx_rows_say_that_nobody_ran_them() {
    // the other four rows of the round are added by a script once their hashes are known, so only what is in the list is checked
    let twins = [
        ("gemma-3-270m-it-4bit", "gemma3-270m"),
        ("gemma-3-1b-it-qat-4bit", "gemma3-1b"),
        ("gemma-3-4b-it-qat-4bit", "gemma3-4b"),
        ("phi-3.5-mini-instruct-4bit", "phi-3.5-mini"),
        ("phi-4-mini-instruct-4bit", "phi-4-mini"),
        ("smollm3-3b-4bit", "smollm3-3b"),
        ("minicpm5-2b-mlx-4bit", "minicpm5-2b"),
    ];
    for id in ["gemma-3-4b-it-qat-4bit", "phi-4-mini-instruct-4bit", "smollm3-3b-4bit"] {
        assert!(crate::catalog_mlx::find(id).is_some(), "{id}");
    }
    for (id, gguf) in twins {
        let other = if plant() == 7 { "qwen3-0.6b" } else { gguf };
        let (a, b) = (crate::fit_data::row_for_mlx(id).unwrap_or_else(|| panic!("{id}")), crate::fit_data::row_for(other).unwrap());
        assert_eq!((a.name, a.layers, a.kv_full, a.kv_local, a.ctx_train), (b.name, b.layers, b.kv_full, b.kv_local, b.ctx_train), "{id}");
        let Some(e) = crate::catalog_mlx::find(id) else { continue };
        let note = if plant() == 6 { "" } else { e.note_key };
        assert_eq!((e.bits, e.group, note), (4, 64, "mlx_note_untested"), "{id}");
        assert!(e.total_size() < 5_000_000_000, "{id}");
    }
}
