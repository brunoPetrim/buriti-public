//! Catálogo básico de modelos. A lista é estática e muda com o tempo.
//! Tamanhos e SHA-256 foram lidos dos cabeçalhos do Hugging Face (X-Linked-Size / X-Linked-ETag)
//! em 21/11/2026; o download confere o SHA-256 antes de aceitar o arquivo.
//!
//! The rows live in `src/catalog/data.json` (compiled into the program; read by `data.rs`), one object per model, with a `note` for the
//! reason behind a row (never served). After an edit: `node tools/catalog-data.js stamp`. A program built with `BURITI_NO_EMBED=1` (development
//! only, `build.rs`) reads the file from the repository folder, so a new row or a text fix needs a restart and no compile.

use crate::embed::Rows;

pub(crate) mod data;

pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub min_ram_gb: u32,
    /// o motor próprio do Buriti já sabe rodar este modelo (hoje: arquiteturas Qwen2 e Llama 3.x)
    pub native: bool,
    // Metadados neutros de idioma (fonte: model card oficial; conferidos em 22/11/2026).
    /// organização que desenvolveu o modelo
    pub provider: &'static str,
    /// mês de lançamento "AAAA-MM"
    pub released: &'static str,
    /// número de parâmetros, como no model card (ex.: "1.54B")
    pub params: &'static str,
    /// contexto máximo nativo em milhares de tokens
    pub ctx_k: u32,
    pub license: &'static str,
    /// a licença só permite pesquisa/avaliação (uso comercial exige pedir licença ao autor)
    pub non_commercial: bool,
    /// idiomas: "29+", "100+", "8" (oficialmente suportados)
    pub langs: &'static str,
    /// o modelo rende bem melhor em ingles: o chat avisa (independe do idioma da interface)
    pub english_best: bool,
    /// tem modo de raciocínio (<think>)
    pub thinking: bool,
    /// modelo voltado a programação: nunca é o "recomendado para o seu PC" na interface
    pub coding: bool,
    /// modelo de embeddings (`/v1/embeddings`): não é de conversa, fica fora do seletor de modelo e vira o padrão da rota (D87)
    pub embedding: bool,
    /// made for translation (D129): the Translate button of the chat is enabled only with a model that has this flag
    pub translation: bool,
    /// reranker (`/v1/rerank`, D152): always also `embedding: true` so every "not a chat model" rule applies, but it is never an
    /// embedder for the document search
    pub rerank: bool,
    /// decision model (A40, D491: Cloudflare Clef): scores typed questions in one pass and writes no text (`/v1/systemone`). Always also `embedding: true`
    /// so every "not a chat model" rule applies, but it is never an embedder for the document search and never a reranker
    pub decision: bool,
}

pub static CATALOG: Rows<CatalogEntry> = Rows(|| data::get().models);

/// Arquivo extra de um modelo com visão ou áudio: o `mmproj` (codificador de imagem ou de áudio + conector), baixado junto
/// e conferido por SHA-256.
/// Fica ao lado do modelo como `<nome do modelo sem .gguf>.mmproj.gguf` (é onde o motor próprio o procura).
pub struct MmprojFile {
    /// `id` da entrada do catálogo a que pertence
    pub model_id: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    /// empty = image encoder (vision); otherwise audio encoder, and these are the languages (ISO 639-1) the model's card
    /// lists as covered
    pub audio_languages: &'static [&'static str],
}

/// Tamanhos e SHA-256 lidos dos cabeçalhos do Hugging Face (X-Linked-Size / X-Linked-ETag) em 23/11/2026.
/// Voxtral: size and SHA-256 from the Hugging Face tree API on 2026-11-30; languages from the model card.
pub static MMPROJ: Rows<MmprojFile> = Rows(|| data::get().mmproj);

/// What a model got right and wrong in real runs of the fixed small tasks (`agent::trial`, ROADMAP 141). Each pair is [right, counted runs] of a kind.
/// Only models that were really tried have a row; the others say on their card that nobody tried them with files.
#[derive(Debug, serde::Serialize)]
pub struct Tried {
    #[serde(skip)]
    pub model_id: &'static str,
    /// the version of the tasks (`agent::trial::SET`)
    pub set: u32,
    /// the day of the runs, `2026-12-28`
    pub date: &'static str,
    /// how many times each task ran
    pub runs: u32,
    pub files: [u32; 2],
    pub sums: [u32; 2],
    pub sheet: [u32; 2],
    pub missing: [u32; 2],
    pub calls: [u32; 2],
    /// the mistake seen again and again, a key of `agent::trial::MISTAKES`; empty when there is none
    pub mistake: &'static str,
}

pub static TRIED: Rows<Tried> = Rows(|| data::get().tried);

pub fn tried_for(model_id: &str) -> Option<&'static Tried> {
    TRIED.iter().find(|t| t.model_id == model_id)
}

/// Audio models whose card names no list of languages (their `audio_languages` is empty on purpose).
static AUDIO_WITHOUT_LANGUAGE_LIST: Rows<&'static str> = Rows(|| data::get().audio_without_language_list);

impl MmprojFile {
    /// Is this the audio encoder of a model (else: the image encoder)?
    pub fn hears_audio(&self) -> bool {
        #[cfg(test)]
        if std::env::var("BURITI_PLANT_A27_G4AUD").is_ok_and(|v| v == "1") {
            return !self.audio_languages.is_empty();
        }
        !self.audio_languages.is_empty() || AUDIO_WITHOUT_LANGUAGE_LIST.contains(&self.model_id)
    }
}

pub fn mmproj_for(model_id: &str) -> Option<&'static MmprojFile> {
    MMPROJ.iter().find(|m| m.model_id == model_id)
}

/// Nome local do mmproj de uma entrada: `<arquivo do modelo sem .gguf>.mmproj.gguf`.
pub fn mmproj_file(e: &CatalogEntry) -> String {
    format!("{}.mmproj.gguf", e.file.strip_suffix(".gguf").unwrap_or(e.file))
}

/// Models whose architecture was checked on a synthetic or layer-sliced file against llama.cpp, but whose FULL model was not run end to end
/// (docs/ROADMAP.md, "Very large models: how to test the own engine without the whole file"). Shown as "experimental" next to the verified
/// own-engine chip; `native: true` stays reserved for a validation of the real model. Entries: Qwen3.5 2B (D172: tokens equal llama.cpp, quantized error ratio 0.87, the 4-layer F32 copy exact; the full 2B was not compared in F32) and gpt-oss 20B (D171). Qwen3.5 0.8B was the first and moved to native: true in D172 (the BF16 gap is llama.cpp's own BF16 path: on the F32-widened weights the logits agree to 0.0006).
///
/// Since 2026-12-12 (owner's rule, D240) the list also holds every model the own engine has the architecture for but nobody could compare
/// with llama.cpp on the real file (too big for the development machine, or compared only in part): the own engine is tried FIRST, a
/// "not supported" error (architecture, quantization, tokenizer, chat template, split file) still falls back to llama.cpp, and anything
/// else is for the user to report from the Help page. The rule for `native: true` did NOT change. What the engine cannot run at all
/// (a missing architecture or a split-file reader) is NOT here: it is in docs/ROADMAP.md, "Own-engine coverage of the catalog", block B.
/// Added then: the encoders bge-m3, bge-reranker-v2-m3 and EmbeddingGemma 300M (D178; `native: true` since a70), GLM-OCR and Granite Docling (D180, D191), the three
/// DeepSeek-R1 distills (Qwen2/Qwen3 architectures; the 0528 YaRN check is pending), Qwen3.8-27B in two quantizations (arch qwen35) and
/// Qwen3-Coder-Next UD-IQ1_S (arch qwen3next; its 4-file Q4_K_M needs the split reader).
pub static NATIVE_EXPERIMENTAL: Rows<&'static str> = Rows(|| data::get().native_experimental);

#[cfg(test)]
#[path = "catalog_a21_oss_tests.rs"]
mod a21_oss_tests;

#[cfg(test)]
#[path = "catalog_a34_tests.rs"]
mod a34_tests;

/// True when the own engine is tried for this entry: verified or experimental.
pub fn own_engine_tries(e: &CatalogEntry) -> bool {
    native_state(e) != "no"
}

/// "verified" (`native: true`), "experimental" (listed in `NATIVE_EXPERIMENTAL`) or "no" (llama.cpp only).
/// TEST ONLY (`cfg!(test)`): since 2026-12-13 every catalog entry is verified or experimental, so the "llama.cpp only" branch of the program (the
/// fall-back, the swap judged on the engine that will serve it) would have no entry to be tested with. In the test build this entry reads as "no".
pub const TEST_LLAMA_ONLY: &[&str] = &["ministral-3-8b"];

pub fn native_state(e: &CatalogEntry) -> &'static str {
    if e.native {
        "verified"
    } else if cfg!(test) && TEST_LLAMA_ONLY.contains(&e.id) {
        "no"
    } else if NATIVE_EXPERIMENTAL.contains(&e.id) {
        "experimental"
    } else {
        "no"
    }
}

pub fn find(id: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|e| e.id == id)
}

/// One file of a split model (D131: llama.cpp `gguf-split`, `name-00001-of-0000N.gguf`).
pub struct SplitPart {
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// The files of a catalog model that is split. A single-file entry has no row here and works exactly as before. For a row:
/// `parts` lists EVERY shard in order, the entry's `file`, `url` and `sha256` are those of the first shard (the file the
/// engine is opened by) and the entry's `size` is the TOTAL of all the shards (what the card and the disk check show).
/// Every size and hash must be re-read from the Hugging Face API (`?blobs=true`, `lfs.sha256`) before a row is added.
pub struct SplitModel {
    pub model_id: &'static str,
    pub parts: &'static [SplitPart],
}

pub static SPLITS: Rows<SplitModel> = Rows(|| data::get().splits);

pub fn parts_for(model_id: &str) -> Option<&'static [SplitPart]> {
    SPLITS.iter().find(|s| s.model_id == model_id).map(|s| s.parts)
}

/// How many files the model has on the disk (1 for a plain entry).
pub fn part_count(e: &CatalogEntry) -> usize {
    parts_for(e.id).map_or(1, <[SplitPart]>::len)
}

/// Is the model complete in `dir`: every shard and the companion `mmproj` when it has one.
pub fn is_installed(dir: &std::path::Path, e: &CatalogEntry) -> bool {
    let parts_ok = match parts_for(e.id) {
        Some(parts) => parts.iter().all(|p| dir.join(p.file).is_file()),
        None => dir.join(e.file).is_file(),
    };
    parts_ok && mmproj_for(e.id).is_none_or(|_| dir.join(mmproj_file(e)).is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_files_belong_to_entries_and_have_real_hashes() {
        let hex = |s: &str| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
        for e in CATALOG {
            assert!(hex(e.sha256), "{}: sha256", e.id);
        }
        for m in MMPROJ {
            assert!(find(m.model_id).is_some(), "{}", m.model_id);
            assert!(hex(m.sha256) && m.size > 0, "{}", m.model_id);
        }
        let vox = mmproj_for("voxtral-mini-3b").unwrap();
        assert_eq!(vox.audio_languages, ["en", "fr", "de", "es", "it", "pt", "nl", "hi"]);
        assert!(find("voxtral-mini-3b").unwrap().native, "audio and text compared with llama.cpp (D102, D107)");
        assert!(mmproj_for("smolvlm-500m").unwrap().audio_languages.is_empty());
        assert!(mmproj_for("qwen3vl-2b").unwrap().audio_languages.is_empty());
        // Gemma 4 hears, but its card names no list of languages
        for id in ["gemma4-e2b", "gemma4-e2b-qat", "gemma4-e4b"] {
            let m = mmproj_for(id).unwrap();
            assert!(m.hears_audio() && m.audio_languages.is_empty(), "{id}");
        }
        assert!(vox.hears_audio() && !mmproj_for("qwen3vl-2b").unwrap().hears_audio());
        assert!(find("qwen3vl-2b").unwrap().native, "compared with llama.cpp (D105)");
    }

    #[test]
    fn d121_entries_are_consistent_and_not_native() {
        let ids = ["glm-ocr", "granite-docling-258m", "translategemma-4b", "embeddinggemma-300m", "bge-m3", "gpt-oss-20b"];
        for id in ids {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            // TranslateGemma was validated against llama.cpp on 2026-12-02 (D129), the two embedders in D178 (promoted in a70)
            assert_eq!(e.native, matches!(id, "translategemma-4b" | "embeddinggemma-300m" | "bge-m3"), "{id}: native only after a validation against llama.cpp");
            assert!(e.url.starts_with("https://huggingface.co/") && e.url.ends_with(e.file), "{id}: url/file");
            assert!(e.size > 0 && !e.non_commercial, "{id}");
        }
        // unique ids and files across the whole catalog
        for (i, a) in CATALOG.iter().enumerate() {
            for b in &CATALOG[i + 1..] {
                assert!(a.id != b.id && a.file != b.file, "duplicate {} / {}", a.id, b.id);
            }
        }
        assert!(find("embeddinggemma-300m").unwrap().embedding && find("bge-m3").unwrap().embedding);
        assert!(mmproj_for("glm-ocr").is_some_and(|m| m.audio_languages.is_empty() && m.size == 484_403_648));
        assert!(mmproj_for("granite-docling-258m").is_some_and(|m| m.audio_languages.is_empty()));
        // heavy model: the "recommended" rule (min_ram_gb <= RAM / 2) must not pick it below 32 GB
        let g = find("gpt-oss-20b").unwrap();
        assert!(g.min_ram_gb * 2 > 16 + 8 && g.thinking && g.size > 12_000_000_000);
    }

    /// D156: the catalog texts must not claim more than was measured. TranslateGemma translates in the plain chat only
    /// with its long official instruction (the Translate window adds it); Granite Docling was tried on one synthetic
    /// page (title missed, table flattened), so no claim of table structure or full-page reading.
    #[test]
    fn d156_catalog_texts_do_not_overclaim() {
        let tg = find("translategemma-4b").unwrap().desc;
        assert!(tg.contains("Translate button") && tg.contains("long official instruction"), "window recommended, chat needs the instruction");
        assert!(tg.contains("not translated unless"), "plain chat limit visible");
        let gd = find("granite-docling-258m").unwrap().desc;
        assert!(gd.contains("missed the title") && gd.contains("flattened a table"), "the measured limits stay visible");
        assert!(gd.contains("synthetic"), "says what it was tried on");
        // the old claim: a list of structures the model was never shown to produce
        assert!(!gd.contains("headings, tables, code, formulas"), "no claim of structure");
        assert!(!gd.contains("converts a page image into structured text"), "no claim of conversion");
    }

    /// D141: DeepSeek-R1 distills and the very large split models are data only: never native, hashes and sizes consistent.
    #[test]
    fn d141_distills_and_huge_models_are_data_only() {
        let hex = |s: &str| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
        for id in ["deepseek-r1-distill-qwen-1.5b", "deepseek-r1-distill-llama-8b", "deepseek-r1-distill-qwen-14b"] {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            // native only where the real model was compared with llama.cpp (D155: the 1.5B on the F16 file; D170: the 8B on Q8_0 and Q4_K_M); the 14B stays false
            assert!(e.native == (id == "deepseek-r1-distill-qwen-1.5b" || id == "deepseek-r1-distill-llama-8b") && e.thinking && !e.non_commercial && !e.coding && !e.embedding, "{id}");
            assert!(e.url.starts_with("https://huggingface.co/unsloth/") && e.url.ends_with(e.file) && hex(e.sha256), "{id}");
            assert!(parts_for(id).is_none() && e.license.starts_with("MIT"), "{id}");
            // a file of this size needs at least that much RAM
            assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        }
        assert!(find("deepseek-r1-distill-llama-8b").unwrap().license.contains("Llama 3.1"), "the Llama licence must be named");
        // v1: the two newer distills are data until the owner-authorized llama.cpp comparison is done
        for (id, file, size) in [("deepseek-r1-0528-qwen3-8b", "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf", 5_027_785_216u64), ("deepseek-r1-distill-qwen-7b", "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", 4_683_073_248u64)] {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            assert!(!e.native && e.thinking && !e.non_commercial && !e.coding && !e.embedding, "{id}");
            assert!(e.file == file && e.size == size && hex(e.sha256) && e.url == format!("https://huggingface.co/unsloth/{}-GGUF/resolve/main/{file}", file.trim_end_matches("-Q4_K_M.gguf")), "{id}");
            assert!(parts_for(id).is_none() && e.license.starts_with("MIT") && u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        }
        for id in ["qwen3.8-flash-next", "glm-5.3-flash-iq1s", "glm-5.3-flash", "glm-5.3-iq1s"] {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            let parts = parts_for(id).unwrap_or_else(|| panic!("{id}: no SPLITS row"));
            assert!(!e.native && !e.non_commercial && e.size > 90_000_000_000, "{id}");
            assert!(parts.iter().all(|p| hex(p.sha256) && p.url.starts_with("https://huggingface.co/unsloth/")), "{id}");
            // the whole file has to fit in RAM for the first run, so the "recommended" rule (RAM / 2) must never pick it
            assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
            assert!(e.desc.contains("Nothing was tested at this size"), "{id}: the warning");
        }
        assert!(find("qwen3.8-flash-next").unwrap().desc.contains("AI work assistant"), "Qwen licence clause");
        // A21: the image encoders of the huge Flash models (F16 files from the unsloth repos, hashes read from the Hub tree API)
        for (id, size, sha) in [("qwen3.8-flash-next", 904_004_000u64, "1f7b7f0b984cf065c604360c29c8098362ed61b290db0ff12c6f360bb1a8a980"), ("glm-5.3-flash", 1_128_047_296, "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947"), ("glm-5.3-flash-iq1s", 1_128_047_296, "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947")] {
            let m = mmproj_for(id).unwrap_or_else(|| panic!("{id}: no mmproj row"));
            assert!(m.size == size && m.sha256 == sha && m.audio_languages.is_empty() && m.url.starts_with("https://huggingface.co/unsloth/") && m.url.ends_with("/resolve/main/mmproj-F16.gguf"), "{id}");
            assert!(find(id).unwrap().desc.contains("image encoder (mmproj"), "{id}: the text must say the encoder is downloaded");
        }
        assert!(find("glm-5.3-iq1s").unwrap().desc.contains("security review"), "GLM-5.3 licence clause");
        assert!(mmproj_for("glm-5.3-iq1s").is_none(), "the full GLM-5.3 is a different repo: no row without a read hash");
    }

    /// A21 (items 4 and 10): the Qwen3-Reranker 8B and Qwen-SEA-LION v5 9B rows are pinned (sizes, urls, hashes, flags), and the Mistral 7B v0.3 text states
    /// that its card names no language.
    #[test]
    fn a21_new_rows_are_pinned() {
        let r8 = find("qwen3-reranker-8b").unwrap();
        assert_eq!((r8.file, r8.size, r8.min_ram_gb, r8.params, r8.license), ("qwen3-reranker-8b-q8_0.gguf", 8_707_188_288, 12, "8B", "Apache 2.0"));
        assert_eq!(r8.sha256, "b9c32748fdb36557b3216aa2aed1bac761848dd5fc182cc1bfb107d8a5d031fe");
        assert_eq!(r8.url, "https://huggingface.co/dean2155/Qwen3-Reranker-8B-Q8_0-GGUF/resolve/main/qwen3-reranker-8b-q8_0.gguf");
        assert!(!r8.native && native_state(r8) == "experimental" && r8.rerank && r8.embedding && !r8.thinking && !r8.coding && !r8.translation && !r8.non_commercial);
        assert!(r8.desc.contains("5 GB") && r8.desc.contains("could not run"), "it must say the developers could not run it");
        assert!(parts_for("qwen3-reranker-8b").is_none() && mmproj_for("qwen3-reranker-8b").is_none());
        let s = find("qwen-sea-lion-v5-9b").unwrap();
        assert_eq!((s.file, s.size, s.min_ram_gb, s.ctx_k, s.license, s.langs), ("Qwen-SEA-LION-v5-9B-Q4_K_M.gguf", 5_780_092_064, 8, 256, "MIT", "9"));
        assert_eq!(s.sha256, "3195c10774580dc2ae8f0135b94bfefb0f4d0866d0aed797ad7837437783c107");
        assert_eq!(s.url, "https://huggingface.co/aisingapore/Qwen-SEA-LION-v5-9B-GGUF/resolve/main/Qwen-SEA-LION-v5-9B-Q4_K_M.gguf");
        assert!(!s.native && native_state(s) == "experimental" && s.thinking && !s.rerank && !s.embedding && !s.non_commercial);
        for l in ["Burmese", "Chinese", "English", "Indonesian", "Filipino", "Malay", "Tamil", "Thai", "Vietnamese"] {
            assert!(s.desc.contains(l), "{l}");
        }
        assert!(mmproj_for("qwen-sea-lion-v5-9b").is_none(), "text only here");
        // honest about what the card says
        assert!(find("mistral-7b-v0.3").unwrap().desc.contains("model card names none"));
        // both rows are above the 'Nos ajude' cut: not offered there
        assert!(r8.size > 2_500_000_000 && s.size > 2_500_000_000);
    }
    /// The three own-engine states (ROADMAP, "Very large models"): "verified" is exactly `native: true`; "experimental" is a separate list whose
    /// entries exist, are not native (the two promises never overlap) and are listed once; everything else is "no".
    #[test]
    fn native_state_has_three_exclusive_states() {
        for e in CATALOG.iter() {
            let s = native_state(e);
            assert_eq!(s == "verified", e.native, "{}", e.id);
            if !TEST_LLAMA_ONLY.contains(&e.id) {
                assert_eq!(s == "experimental", !e.native && NATIVE_EXPERIMENTAL.contains(&e.id), "{}", e.id);
            }
            assert!(["verified", "experimental", "no"].contains(&s), "{}", e.id);
        }
        for (i, id) in NATIVE_EXPERIMENTAL.iter().enumerate() {
            let e = find(id).unwrap_or_else(|| panic!("experimental id {id} is not in the catalog"));
            assert!(!e.native, "{id}: verified and experimental at once");
            assert!(!NATIVE_EXPERIMENTAL[..i].contains(id), "{id} listed twice");
        }
    }

    /// D240: the own engine is tried for the verified and the experimental entries, and for those only. What it cannot run at all (a
    /// missing architecture or the split-file reader; docs/ROADMAP.md, block B) stays llama.cpp-only, and the encoder gate follows.
    #[test]
    fn the_own_engine_is_tried_for_verified_and_experimental_entries_only() {
        for e in CATALOG.iter() {
            if TEST_LLAMA_ONLY.contains(&e.id) {
                continue; // reads as "no" in the test build only
            }
            assert_eq!(own_engine_tries(e), e.native || NATIVE_EXPERIMENTAL.contains(&e.id), "{}", e.id);
        }
        for id in ["qwen3-reranker-4b", "qwen3-reranker-8b", "qwen-sea-lion-v5-9b", "glm-ocr", "granite-docling-258m", "qwen3.8-27b", "qwen3.8-flash-next", "glm-5.3-iq1s", "glm-5.3-flash", "glm-5.3-flash-iq1s", "qwen4-35b-a3b", "qwen4-35b-a3b-iq2", "qwen4-35b-a3b-iq1s", "qwen3-coder-next-iq1s", "deepseek-r1-0528-qwen3-8b", "devstral-small-2-24b", "deepseek-v2-lite-chat", "laguna-xs-2.1", "laguna-s-2.1", "qwen3-coder-next"] {
            assert_eq!(native_state(find(id).unwrap()), "experimental", "{id}");
        }
        // a70 (D531): compared with llama-server b13683 on the real files and approved by the owner on 2026-12-28
        for id in ["qwen3.5-2b", "qwen3-4b-2507", "ministral-3-3b", "ternary-bonsai-2-2b", "ternary-bonsai-2-9b", "bge-m3", "bge-reranker-v2-m3", "embeddinggemma-300m"] {
            assert!(native_state(find(id).unwrap()) == "verified" && !find(id).unwrap().desc.contains("EXPERIMENTAL"), "{id}");
        }
        // the encoder gate lets them into the own engine without the diagnostic switch
        for id in ["bge-m3", "bge-reranker-v2-m3", "embeddinggemma-300m"] {
            assert!(crate::native::model::encoder::enabled_for(find(id).unwrap().file), "{id}");
        }
    }

}

// A24 (item 10: Kimi K3 and Nemotron Bolt rows): tests in their own file
#[cfg(test)]
#[path = "catalog_a24_tests.rs"]
mod a24_tests;

// A21 (Liquid LFM2.5 and LFM3 rows): tests in their own file so the shared test module above stays untouched
#[cfg(test)]
#[path = "catalog_lfm_tests.rs"]
mod lfm_tests;

// A24 (item 12): the three WordPiece embedders
#[cfg(test)]
#[path = "catalog_wpm_tests.rs"]
mod wpm_tests;

// A40 (D491): the Clef decision-model rows: tests in their own file
#[cfg(test)]
#[path = "catalog_clef_tests.rs"]
mod clef_tests;

// a64 (item 94): the dedicated translation model
#[cfg(test)]
#[path = "catalog_mt_tests.rs"]
mod mt_tests;

// a70 (ROADMAP 144 to 147): Qwen3 4B 2507, Gemma 4 E2B QAT, Qwen3-VL 4B, Hy-MT3
#[cfg(test)]
#[path = "catalog_a70_tests.rs"]
mod a70_tests;

// a71: Granite 4.2 8B, Gemma 3 270M, Mistral Small 4 119B and the MLX rows
#[cfg(test)]
#[path = "catalog_a71_tests.rs"]
mod a71_tests;

// a74 (ROADMAP 171): Aion 1.0 Instruct 2.3B (the Domyn Edge 4B preview row was taken out on 2026-12-31)
#[cfg(test)]
#[path = "catalog_a74_h2_tests.rs"]
mod a74_h2_tests;

// a76: the three base code models proven on the own engine (DeepSeek Coder 1.3B base, Granite 3B Code Base 2K, CodeGemma 2B)
#[cfg(test)]
#[path = "catalog_a76_tests.rs"]
mod a76_tests;
