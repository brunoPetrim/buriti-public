//! a76 (owner, 2027-01-01): the three base code models of D558 enter the catalog as proven on the own engine: DeepSeek Coder 1.3B base, Granite 3B
//! Code Base 2K and CodeGemma 2B. The sizes and hashes are the LFS size and oid of the Hugging Face API, equal to the local files hashed on
//! 2027-01-01; the layouts were read from the headers of those files. They are completion (fill-in-the-middle) models without a chat template: every
//! list that keeps such a model out of chat has to name them.
use super::*;

/// `BURITI_PLANT_A76_CODEROWS=<n>`, read once per process: 1 a changed hash digit, 2 a row read as experimental, 3 a row missing from the list of
/// completion-only models, 4 the licence with limits read as Apache 2.0, 5 a layout row with one layer more.
fn plant() -> u8 {
    static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A76_CODEROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// (id, repository, file, size, sha256, minimum memory, licence, context in thousands, architecture, layers, K+V elements per token)
type Row = (&'static str, &'static str, &'static str, u64, &'static str, u32, &'static str, u32, &'static str, u32, u64);
const ROWS: &[Row] = &[
    ("deepseek-coder-1.3b-base", "TheBloke/deepseek-coder-1.3b-base-GGUF", "deepseek-coder-1.3b-base.Q4_K_M.gguf", 873_582_624, "2ad96fe419b897dab9da8c8d0503047dd3ad9b30b7c11f65e0d69bba821e3a9c", 2, "DeepSeek Model License (use restrictions)", 16, "llama", 24, 24 * 2 * 16 * 128),
    ("granite-3b-code-base", "ibm-granite/granite-3b-code-base-2k-GGUF", "granite-3b-code-base.Q4_K_M.gguf", 2_132_497_696, "c803a9bb910be0699501319140329ba0d2850aeb8827389e38f24e8370f04293", 4, "Apache 2.0", 2, "llama", 32, 32 * 2 * 32 * 80),
    ("codegemma-2b", "bartowski/codegemma-2b-GGUF", "codegemma-2b-Q4_K_M.gguf", 1_630_262_400, "4747caaf4dc51a6e7ad6df5fe26f4c485d847998bd58933eaf011f76e5273c14", 4, "Gemma Terms of Use", 8, "gemma", 18, 18 * 2 * 256),
];

#[test]
fn a76_code_rows_are_what_the_hub_said() {
    for (id, repo, file, size, sha, ram, license, ctx_k, arch, layers, kv_full) in ROWS {
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        let hash = if plant() == 1 { e.sha256.replacen(&e.sha256[..1], "x", 1) } else { e.sha256.to_string() };
        assert_eq!((e.file, e.size, hash.as_str(), e.min_ram_gb, e.ctx_k), (*file, *size, *sha, *ram, *ctx_k), "{id}");
        assert_eq!(e.url, format!("https://huggingface.co/{repo}/resolve/main/{file}"), "{id}");
        // the licence string is what shows the limit: `web/licence.js` maps these two to the notices `lic_deepseek` and `lic_gemma`
        let lic = if plant() == 4 { "Apache 2.0" } else { e.license };
        assert_eq!(lic, *license, "{id}");
        // proven against llama.cpp on the real file (D558 and the Q8_0 run of CodeGemma on 2027-01-01): verified, never in the experimental list
        let state = if plant() == 2 { "experimental" } else { native_state(e) };
        assert_eq!((e.native, state, NATIVE_EXPERIMENTAL.contains(id)), (true, "verified", false), "{id}");
        assert!(e.coding && !e.thinking && !e.non_commercial && !e.embedding && !e.rerank && !e.translation && !e.decision, "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size && parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}: one plain file");
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no layout row"));
        let found = if plant() == 5 { a.layers + 1 } else { a.layers };
        assert_eq!((a.name.as_str(), found, a.kv_full, a.kv_local, a.window, a.moe), (*arch, *layers, *kv_full, 0, 0, false), "{id}");
        assert_eq!(a.ctx_train, *ctx_k * 1024, "{id}: the context of the header is the one the row shows");
    }
}

/// Base models without a chat template: the advisor never offers them for chat, and the text says what they are and what was measured, no more.
#[test]
fn a76_code_rows_are_completion_models_and_say_so() {
    for (i, (id, ..)) in ROWS.iter().enumerate() {
        let e = find(id).unwrap();
        let listed = crate::advisor::COMPLETION_ONLY.contains(id) && !(plant() == 3 && i == 0);
        assert!(listed, "{id}: a base model must be in COMPLETION_ONLY (and in BASE_FILES of helpme/steps/llama.rs and NOT_CHAT of web/index.html)");
        for needle in ["not chat-tuned", "fills a gap in the middle", "checked against llama.cpp on the real file", "four of four"] {
            assert!(e.desc.contains(needle), "{id}: the text misses {needle:?}");
        }
        // nothing that was not measured: no experimental mark on a verified row, and no claim about the processor or the graphics card
        for word in ["EXPERIMENTAL", "processor only", "GPU"] {
            assert!(!e.desc.contains(word), "{id}: the text says {word:?}");
        }
        // small enough for the list of the Help us page on a computer with 4 GB; a model without a recorded answer is listed too
        assert!(crate::helpme::plan::battery_candidate(e, 4096), "{id}");
    }
    // the limit of each licence is in the text too, besides the notice of the licence box
    assert!(find("deepseek-coder-1.3b-base").unwrap().desc.contains("forbidden uses"));
    assert!(find("codegemma-2b").unwrap().desc.contains("prohibited use policy"));
    assert!(find("granite-3b-code-base").unwrap().desc.contains("Apache 2.0") && find("granite-3b-code-base").unwrap().desc.contains("2K tokens"));
}

// ------------------------------------------------------------------------------------------------ the six architectures of round a76
// Spark-X2.5 (1.7B and 4B), K2-Horizon 3.7B, Maple preview 20B-A1B, DFM Mimir v1.8 (1B and Mini), Quark 150M and EmbeddingGemma 2 (text): written from
// the llama.cpp source in round a76 and tested on synthetic models only. Until a comparison on the real file they are `native: false`, listed as
// experimental, and the text of each row opens with that state and keeps what the owner decided the user has to read (2027-01-01). Sizes and hashes:
// the LFS size and oid of the Hugging Face API (the survey of the round, 2027-01-01); no file was downloaded.
// Plants of this part (`BURITI_PLANT_A76_CODEROWS`): 6 a changed hash digit, 7 a row read as verified, 8 the text loses the word EXPERIMENTAL.
struct NewRow {
    id: &'static str,
    repo: &'static str,
    file: &'static str,
    size: u64,
    sha: &'static str,
    ram: u32,
    license: &'static str,
    ctx_k: u32,
    /// the layout row: architecture, layers (cache slots for `hrm_text`), mixture of experts, context of the header
    arch: &'static str,
    layers: u32,
    moe: bool,
    ctx_train: u32,
    /// what the text has to keep
    says: &'static [&'static str],
}
const MIMIR_SAYS: &[&str] = &[
    "not the PrefixLM mode the authors trained, so answers may be worse than with the authors' own runtime",
    "\"These weights require an HRM-aware runtime with PrefixLM support.\"",
    "\"The weight license is Apache-2.0; tokenizer origins and applicable upstream terms remain relevant independently of the weight license.\"",
    "\"Training combines public sources with agreement-backed DBC/Lex.dk material; public downloads alone are not sufficient to reconstruct that material.\"",
    "the weights are Apache 2.0",
];
const SPARK_SAYS: &[&str] = &["more than 200 languages without listing them", "Portuguese is not named", "Apache 2.0 licence"];
const NEW_ROWS: &[NewRow] = &[
    NewRow { id: "spark-x2.5-1.7b", repo: "XHToken/Spark-X2.5-1.7B-GGUF", file: "Spark-X2.5-1.7B-Q4_K_M.gguf", size: 1_107_457_856, sha: "902bde2522394954ac17821b3e5fd0df02defbc6944f122253f2580acf0503f4", ram: 3, license: "Apache 2.0", ctx_k: 1024, arch: "spark2_5", layers: 28, moe: false, ctx_train: 1_048_576, says: SPARK_SAYS },
    NewRow { id: "spark-x2.5-4b", repo: "XHToken/Spark-X2.5-4B-GGUF", file: "Spark-X2.5-4B-Q4_K_M.gguf", size: 2_600_224_352, sha: "adfcfa19a4ed6a5985da8bf565fe15f8e1a7e131d79bae2d19d48d1c40109428", ram: 5, license: "Apache 2.0", ctx_k: 1024, arch: "spark2_5", layers: 36, moe: false, ctx_train: 1_048_576, says: SPARK_SAYS },
    NewRow { id: "k2-horizon-3.7b", repo: "IFM/K2-Horizon-3.7B-GGUF", file: "K2-Horizon-4B-Q4_K_M.gguf", size: 3_156_598_144, sha: "07773aed93890d4f5d08b421430000d5c8d73cefc74fbdc32e67d820f23207b2", ram: 6, license: "Apache 2.0", ctx_k: 512, arch: "k2-horizon", layers: 36, moe: false, ctx_train: 524_288, says: &["Tool calls are refused on the own engine", "the thinking can be switched off or limited", "Apache 2.0 licence"] },
    NewRow { id: "maple-preview-20b-a1b", repo: "deepgrove/maple-preview-GGUF", file: "maple-preview-TQ1_0-head-Q4_K.gguf", size: 4_984_016_416, sha: "54016e4d543bd688829e67103fc85b8396db94b7f8eb3f81fa95884e44393872", ram: 10, license: "MIT", ctx_k: 128, arch: "maple", layers: 24, moe: true, ctx_train: 131_072, says: &["Its card calls it a preview", "\"this preview is focused primarily on raw reasoning and, as such, may underperform on agentic benchmarks\"", "MIT licence"] },
    NewRow { id: "dfm-mimir-v1.8-1b", repo: "danish-foundation-models/DFM-Mimir-v1.8-GGUF", file: "dfm-mimir-v1.8-q4_k_m.gguf", size: 1_167_417_952, sha: "4260bbf62372581866adbc6b97550344c8b6c97e32298dad6ec13b499793163f", ram: 6, license: "Apache 2.0", ctx_k: 4, arch: "hrm_text", layers: 128, moe: false, ctx_train: 4096, says: MIMIR_SAYS },
    NewRow { id: "dfm-mimir-v1.8-mini", repo: "danish-foundation-models/DFM-Mimir-v1.8-Mini-GGUF", file: "dfm-mimir-v1.8-mini-q4_k_m.gguf", size: 487_289_760, sha: "9a7148ecdf8d405cf440a444389d25dd0e06e4d21bb34c3bc7d6217901dcf3f3", ram: 3, license: "Apache 2.0", ctx_k: 4, arch: "hrm_text", layers: 48, moe: false, ctx_train: 4096, says: MIMIR_SAYS },
    NewRow { id: "quark-150m", repo: "empero-ai/Quark-150M-1M-RL-GGUF", file: "Quark-150M-1M-RL-Q8_0.gguf", size: 255_586_944, sha: "a4fcae21182c0a7b38fb3db59949eb9cd81e240799a9c0a9d24e3fc1c6ce551c", ram: 2, license: "Apache 2.0", ctx_k: 1024, arch: "quark", layers: 16, moe: false, ctx_train: 1_048_576, says: &["\"It is not a product and has not been evaluated for production use. It was trained on values and safety conversations, but its safety has not been evaluated.\"", "Apache 2.0 licence"] },
    NewRow { id: "embeddinggemma-2", repo: "ggml-org/embeddinggemma-2-GGUF", file: "embeddinggemma-2-Q8_0.gguf", size: 309_855_456, sha: "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135", ram: 2, license: "Apache 2.0", ctx_k: 8, arch: "gemma-embedding2", layers: 24, moe: false, ctx_train: 262_144, says: &["Not for chat", "Text only here", "pictures and sound are not supported", "Apache 2.0", "\"Deployments must adhere to the Gemma Prohibited Use Policy\""] },
];

/// Out of the experimental list since 0.9.14 (owner, 2027-01-02), each after a comparison with llama.cpp on the real file: Quark, the two Spark-X2.5,
/// K2-Horizon (float-activation runs show rounding on both sides), EmbeddingGemma 2 (vectors against llama-server) and Maple (the whole file, exact with
/// the 16-bit ternary activations; about half the speed of llama.cpp, said in its text). The two Mimir stay.
const VERIFIED_IN_0_9_14: &[&str] = &["quark-150m", "spark-x2.5-1.7b", "spark-x2.5-4b", "k2-horizon-3.7b", "embeddinggemma-2", "maple-preview-20b-a1b"];

#[test]
fn a76_new_arch_rows_are_experimental_and_say_what_the_user_has_to_know() {
    for r in NEW_ROWS {
        let id = r.id;
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        let hash = if plant() == 6 { e.sha256.replacen(&e.sha256[..1], "x", 1) } else { e.sha256.to_string() };
        assert_eq!((e.file, e.size, hash.as_str(), e.min_ram_gb, e.ctx_k, e.license), (r.file, r.size, r.sha, r.ram, r.ctx_k, r.license), "{id}");
        assert_eq!(e.url, format!("https://huggingface.co/{}/resolve/main/{}", r.repo, r.file), "{id}");
        // not verified (the owner decides what leaves the experimental list): tried by the own engine as experimental
        let verified = VERIFIED_IN_0_9_14.contains(&id);
        let state = if plant() == 7 { if verified { "experimental" } else { "verified" } } else { native_state(e) };
        let want = if verified { (true, "verified", false) } else { (false, "experimental", true) };
        assert_eq!((e.native, state, NATIVE_EXPERIMENTAL.contains(&id)), want, "{id}");
        assert!(own_engine_tries(e), "{id}");
        let text = if plant() == 8 { e.desc.replace("EXPERIMENTAL", "Tested").replace("was checked against llama.cpp", "was tried") } else { e.desc.to_string() };
        if verified {
            // a verified row never opens with the experimental state, and says that the own engine was checked on the real file
            assert!(!text.contains("EXPERIMENTAL") && text.contains("Buriti's own engine was checked against llama.cpp on the real file"), "{id}: the text of a verified row");
        } else {
            assert!(text.starts_with("EXPERIMENTAL on the own engine. "), "{id}: the text opens with the state of the own engine");
        }
        // since the real-file runs of round a76 the text says what was compared with llama.cpp, or that nothing was
        assert!(text.contains("llama.cpp"), "{id}: the text says what was compared with llama.cpp");
        for needle in r.says.iter().copied() {
            assert!(text.contains(needle), "{id}: the text misses {needle:?}");
        }
        assert_eq!(e.embedding, id == "embeddinggemma-2", "{id}");
        assert!(!e.coding && !e.non_commercial && !e.rerank && !e.translation && !e.decision, "{id}");
        assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size && parts_for(id).is_none() && mmproj_for(id).is_none(), "{id}: one plain file, no projector");
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no layout row"));
        assert_eq!((a.name.as_str(), a.layers, a.moe, a.ctx_train), (r.arch, r.layers, r.moe, r.ctx_train), "{id}");
    }
    // the encoder keeps its working buffers in the row (no KV cache), and the document search lists it like every embedding row
    assert_eq!(crate::fit_data::row_for("embeddinggemma-2").unwrap().act_per_token, 13_056);
    assert!(crate::search::embedders::entries().any(|e| e.id == "embeddinggemma-2"));
    // none of the chat rows is a completion-only model
    assert!(NEW_ROWS.iter().all(|r| !crate::advisor::COMPLETION_ONLY.contains(&r.id)));
}
