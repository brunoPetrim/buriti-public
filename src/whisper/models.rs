//! The Whisper models Buriti offers for the whisper.cpp engine (D122). GGML `.bin` files of the multilingual models
//! (never the `.en` ones), from the `ggerganov/whisper.cpp` repository on Hugging Face. The SHA-256 and the size of each
//! file are fixed here: a download is accepted only when the hash matches (same rule as the chat models).
//!
//! These rows are NOT in `catalog.rs` on purpose: they are a different kind of file (not a GGUF, not a chat model) with
//! their own folder (`buriti-data/whisper-models`) and their own engine.
//!
//! Licence of the weights: MIT, as the model card of `ggerganov/whisper.cpp` says (checked 2026-12-19; owner decision).
//! OpenAI's own Hugging Face card of large-v3 says Apache 2.0; both are permissive.

pub struct WhisperModel {
    /// Short id used in settings and the API (`[a-z0-9]+`).
    pub id: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

#[cfg(test)]
const BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/";

/// Order = from the lightest to the most accurate (also the order the UI lists them and the order of the fallback).
pub const MODELS: &[WhisperModel] = &[
    WhisperModel {
        id: "tiny",
        file: "ggml-tiny.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        size: 77_691_713,
        sha256: "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
    },
    WhisperModel {
        id: "base",
        file: "ggml-base-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin",
        size: 59_707_625,
        sha256: "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    },
    WhisperModel {
        id: "small",
        file: "ggml-small-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        size: 190_085_487,
        sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    },
    WhisperModel {
        id: "medium",
        file: "ggml-medium-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin",
        size: 539_212_467,
        sha256: "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
    },
    WhisperModel {
        id: "turbo",
        file: "ggml-large-v3-turbo-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        size: 574_041_195,
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    },
    // large-v3 (32 decoder layers; the most accurate and the slowest on a CPU). Size and SHA-256 read from the Hugging Face tree listing
    // of ggerganov/whisper.cpp (LFS oid) on 2026-12-17; the repository card says license: mit (not gated).
    WhisperModel {
        id: "largev3",
        file: "ggml-large-v3-q5_0.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-q5_0.bin",
        size: 1_081_140_203,
        sha256: "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
    },
];

pub fn find(id: &str) -> Option<&'static WhisperModel> {
    MODELS.iter().find(|m| m.id == id)
}

/// Is `id` empty (no choice) or one of the table?
pub fn valid_id(id: &str) -> bool {
    id.is_empty() || find(id).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_well_formed() {
        let mut ids = std::collections::HashSet::new();
        for m in MODELS {
            assert!(ids.insert(m.id), "duplicate id {}", m.id);
            assert!(m.id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()), "{}", m.id);
            assert_eq!(m.sha256.len(), 64, "{}", m.id);
            assert!(m.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{}", m.id);
            assert!(m.file.starts_with("ggml-") && m.file.ends_with(".bin") && !m.file.contains(".en") && !m.file.contains('/'), "{}", m.file);
            assert_eq!(m.url, format!("{BASE_URL}{}", m.file), "{}", m.id);
            assert!(m.size > 10_000_000, "{}", m.id);
        }
        assert_eq!(find("turbo").unwrap().file, "ggml-large-v3-turbo-q5_0.bin");
        assert!(find("large").is_none() && find("").is_none());
        // A20-WHISPER-1: large-v3 q5_0, the last row (the order is from the lightest to the most accurate, and the fallback order)
        let l = find("largev3").unwrap();
        assert_eq!((l.file, l.size), ("ggml-large-v3-q5_0.bin", 1_081_140_203));
        assert_eq!(l.sha256, "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1");
        assert_eq!(MODELS.last().unwrap().id, "largev3");
        assert_eq!(MODELS.len(), 6);
        assert!(MODELS.windows(2).all(|w| w[0].id != w[1].id));
        assert!(valid_id("largev3") && !valid_id("large-v3"));
        assert!(valid_id("") && valid_id("small") && !valid_id("../x"));
    }
}
