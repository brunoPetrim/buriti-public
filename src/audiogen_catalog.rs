//! The catalog of audio generation (text to speech) models. Every model runs ONLY in Buriti's own Rust engine (`src/audiogen/`,
//! `src/onnx/`); there is no other engine for it. One folder per model under `models/audiogen/<id>/`; the download is the existing
//! multi-file folder download (`.part` + SHA-256 per file + one atomic rename of the folder), so a folder of the right name is installed
//! only when every file of the entry is there.
//!
//! Hashes: the `X-Linked-ETag` of the large Hugging Face files (a SHA-256, read over HTTP on 2026-12-22 at the pinned revision), and the
//! SHA-256 of the small `vocab.json` / `config.json` files, which are not LFS files (their ETag is a git hash): they were downloaded as data
//! and hashed. Sizes agree with the Hub tree listing. Study: `docs/studies-2026-12-22/tts-models.md`.
//!
//! The first version speaks Brazilian Portuguese only: the text-to-phoneme step (`src/tts/g2p/`) exists for that language alone. The
//! models themselves know more languages (`planned`); a request for another language is refused (`err_tts_lang_unsupported`).

use std::path::{Path, PathBuf};

/// One file of a model folder.
pub struct AudFile {
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// A voice the catalog shows before the model is installed (the engine reads the real list from the voices file).
pub struct AudVoice {
    pub id: &'static str,
    pub label: &'static str,
    /// "female" or "male" as the model's own config says ("Female 1", "Male 2"); never guessed
    pub gender: &'static str,
}

pub struct AudEntry {
    /// folder name under `models/audiogen/`, also the `model` of `POST /v1/audio/speech`
    pub id: &'static str,
    pub name: &'static str,
    /// architecture family shown as a chip
    pub family: &'static str,
    pub files: &'static [AudFile],
    /// the languages this download can speak NOW (BCP-47-ish, e.g. `pt-BR`)
    pub langs: &'static [&'static str],
    /// languages the model knows but Buriti has no text-to-phoneme step for yet (shown as "soon", refused when asked)
    pub planned: &'static [&'static str],
    pub voices: &'static [AudVoice],
    pub sample_rate: u32,
    pub license: &'static str,
    pub license_url: &'static str,
    /// one plain sentence about what the licence asks of the user (English)
    pub license_note: &'static str,
    /// credits and notices the licence page must list (one line each, English; the Apache and Creative Commons texts are linked, not copied)
    pub credits: &'static [&'static str],
    /// an ask of the maker that is NOT a licence term but that the card shows anyway (empty = none)
    pub maker_request: &'static str,
    /// RAM the model needs while it speaks (weights as the engine holds them plus activations), in MiB: an ESTIMATE from the arithmetic
    pub min_ram_mb: u64,
    /// a plain, honest speed estimate (English). An ESTIMATE, not a measurement: nothing of this ran on the real weights when it was written
    pub speed_note: &'static str,
    /// true until the model ran on its real files AND a person who speaks the language listened to it (a70: false for the four Portuguese entries)
    pub experimental: bool,
    /// false = listed but not downloadable (the engine cannot run it yet); `unavailable` says why
    pub available: bool,
    pub unavailable: &'static str,
    /// size shown for an entry without files (not downloadable): the file it would need
    pub approx_size: u64,
}

impl AudEntry {
    pub fn total_size(&self) -> u64 {
        if self.files.is_empty() {
            self.approx_size
        } else {
            self.files.iter().map(|f| f.size).sum()
        }
    }
}

const APACHE_URL: &str = "https://www.apache.org/licenses/LICENSE-2.0";

const KITTEN_VOICES_PT: &[AudVoice] = &[
    AudVoice { id: "juliana", label: "Juliana", gender: "female" },
    AudVoice { id: "larissa", label: "Larissa", gender: "female" },
    AudVoice { id: "gustavo", label: "Gustavo", gender: "male" },
    AudVoice { id: "caio", label: "Caio", gender: "male" },
];

/// Mini: four Portuguese voices plus nine English-named voices that the model card says also speak the other languages.
const KITTEN_MINI_VOICES_PT: &[AudVoice] = &[
    AudVoice { id: "beatriz", label: "Beatriz", gender: "female" },
    AudVoice { id: "camila", label: "Camila", gender: "female" },
    AudVoice { id: "rafael", label: "Rafael", gender: "male" },
    AudVoice { id: "thiago", label: "Thiago", gender: "male" },
];

const KITTEN_CREDITS: &[&str] = &[
    "Kitten TTS 2 by KittenML, Apache License 2.0 (weights, voice packs and code): https://huggingface.co/KittenML",
    "The architecture follows StyleTTS 2 (MIT, Yinghao Aaron Li et al.) with a PL-BERT text encoder (MIT) and an iSTFTNet vocoder; Buriti runs it in its own Rust engine.",
    "The training data of Kitten TTS 2 is not published by its maker.",
];


/// Pinned revisions of the three repositories (the commit the hashes were read at).
macro_rules! canora_url {
    ($f:literal) => {
        concat!("https://huggingface.co/empiriolabsai/canora-portuguese/resolve/31b9c7c904c196c84c530df7d3211e64dc8cd4b4/", $f)
    };
}

macro_rules! supertonic_url {
    ($f:literal) => {
        concat!("https://huggingface.co/Supertone/supertonic-3/resolve/3cadd1ee6394adea1bd021217a0e650ede09a323/", $f)
    };
}

macro_rules! kitten_url {
    (NANO, $f:literal) => {
        concat!("https://huggingface.co/KittenML/kitten-tts-2-nano/resolve/0843ae614780b04e4260c91b601e374c4b81250d/", $f)
    };
    (PICO, $f:literal) => {
        concat!("https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/a5632deac7d92f6178db814d933eba746a97f2dc/", $f)
    };
    (MINI, $f:literal) => {
        concat!("https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/8e89ae2a718ee4bb893c67d67657e520e6112faf/", $f)
    };
}

/// The models offered. The folder is FLAT with the file names of the repository (the model's own `config.json` names them).
pub static CATALOG: &[AudEntry] = &[
    AudEntry {
        id: "kitten-tts-2-nano-pt",
        name: "Kitten TTS 2 Nano (Portuguese)",
        family: "StyleTTS 2 / iSTFTNet, 17M",
        files: &[
            AudFile { name: "kitten_tts_2_nano_pt.onnx", url: kitten_url!(NANO, "kitten_tts_2_nano_pt.onnx"), size: 17_364_795, sha256: "e7797db01877d02941b755801161b209884f76648386fffdefb4fd889b550152" },
            AudFile { name: "voices_pt.npz", url: kitten_url!(NANO, "voices_pt.npz"), size: 2_089_960, sha256: "080d85a7f4d3b3ab5deb83bd7f4ba3278ef040a0be86b743ca80ad4a9e277807" },
            AudFile { name: "vocab.json", url: kitten_url!(NANO, "vocab.json"), size: 1_313, sha256: "f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046" },
            AudFile { name: "config.json", url: kitten_url!(NANO, "config.json"), size: 21_108, sha256: "165db76ea801f743b41ab922bdb50d0fcd40ea2b03db1dd0c9c3ce240cf73db7" },
        ],
        langs: &["pt-BR"],
        planned: &[],
        voices: KITTEN_VOICES_PT,
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/KittenML/kitten-tts-2-nano",
        license_note: "Free to use, including commercially, under the Apache License 2.0 (keep the notices listed under Credits when you share the model). The maker does not say what audio the voices were trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: KITTEN_CREDITS,
        maker_request: "",
        min_ram_mb: 400,
        speed_note: "about as long as the speech itself on a 2-core laptop: 4.4 seconds of speech took 5.3 seconds, loading included (one short phrase, one run); a little less natural than Mini",
        experimental: false,
        available: true,
        unavailable: "",
        approx_size: 0,
    },
    AudEntry {
        id: "kitten-tts-2-pico-pt",
        name: "Kitten TTS 2 Pico (Portuguese)",
        family: "StyleTTS 2 / iSTFTNet, 7M",
        files: &[
            AudFile { name: "kitten_tts_2_pico_pt.onnx", url: kitten_url!(PICO, "kitten_tts_2_pico_pt.onnx"), size: 7_953_526, sha256: "868599329a26a906c2c77f2a5c1e7e3ebef9be7a2f22c95e5c2d272592c13feb" },
            AudFile { name: "voices_pt.npz", url: kitten_url!(PICO, "voices_pt.npz"), size: 2_089_960, sha256: "8fcc5244c6e9a6ba48e7c80bf2de490203b75729f2e905abaabce95d74f36ad7" },
            AudFile { name: "vocab.json", url: kitten_url!(PICO, "vocab.json"), size: 1_313, sha256: "f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046" },
            AudFile { name: "config.json", url: kitten_url!(PICO, "config.json"), size: 20_304, sha256: "1600abd72549d49eca909e12778e3562a7999f2aa90686072952f48a427a63b2" },
        ],
        langs: &["pt-BR"],
        planned: &[],
        voices: KITTEN_VOICES_PT,
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/KittenML/kitten-tts-2-pico",
        license_note: "Free to use, including commercially, under the Apache License 2.0 (keep the notices listed under Credits when you share the model). The maker does not say what audio the voices were trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: KITTEN_CREDITS,
        maker_request: "",
        min_ram_mb: 300,
        speed_note: "a little faster than the speech itself on a 2-core laptop: 3.8 seconds of speech took 3.1 seconds, loading included (one short phrase, one run); the smallest download of all, with the least natural voice of the three",
        experimental: false,
        available: true,
        unavailable: "",
        approx_size: 0,
    },
    AudEntry {
        id: "kitten-tts-2-mini-pt",
        name: "Kitten TTS 2 Mini (Portuguese)",
        family: "StyleTTS 2 / iSTFTNet, 82M",
        files: &[
            AudFile { name: "kitten_tts_2_mini.onnx", url: kitten_url!(MINI, "kitten_tts_2_mini.onnx"), size: 82_711_386, sha256: "fa821c1cdd8f7fbfdbd5d1cae0a767673871d62696b85af7db059a9bd26b42d2" },
            AudFile { name: "voices_pt.npz", url: kitten_url!(MINI, "voices_pt.npz"), size: 6_792_306, sha256: "83dc34bca3e2c454548d8d63cda7830aa22748cc1a0643fa5bdac445fe8f4f57" },
            AudFile { name: "vocab.json", url: kitten_url!(MINI, "vocab.json"), size: 1_324, sha256: "b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851" },
            AudFile { name: "config.json", url: kitten_url!(MINI, "config.json"), size: 18_475, sha256: "fb960637bf495a6cd363044ca4fb5d358cb7eba7fb3eb233c1914455f64e72fa" },
        ],
        langs: &["pt-BR"],
        planned: &[],
        voices: KITTEN_MINI_VOICES_PT,
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/KittenML/kitten-tts-2-mini",
        license_note: "Free to use, including commercially, under the Apache License 2.0 (keep the notices listed under Credits when you share the model). The maker does not say what audio the voices were trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: KITTEN_CREDITS,
        maker_request: "",
        min_ram_mb: 1200,
        speed_note: "slow on a 2-core laptop: 2.9 seconds of speech took 15 seconds, loading included (one short phrase, one run); the most natural of the three",
        experimental: false,
        available: true,
        unavailable: "",
        approx_size: 0,
    },
    // Ships from the 163.5 MB fp16 file (the int8 file of the maker is clearly worse: UTMOS 3.43 against 4.19). Ran on the real files in D505; the
    // long-sentence defect was fixed in D526.
    AudEntry {
        id: "canora-portuguese",
        name: "Canora Portuguese (Kokoro fine-tune)",
        family: "StyleTTS 2 / iSTFTNet, 82M",
        files: &[
            AudFile { name: "model_fp16.onnx", url: canora_url!("onnx/model_fp16.onnx"), size: 163_524_551, sha256: "dd4cf4ce41886b65fc137e0f555fc8bcb1db42a3214edd37e6d9a15934196d10" },
            AudFile { name: "beatriz.bin", url: canora_url!("voices/beatriz.bin"), size: 522_240, sha256: "2de1d337b1c2083ce6f2968f25899b87e2f3befd7c13046d47b4b1fd23c6e783" },
            AudFile { name: "rafael.bin", url: canora_url!("voices/rafael.bin"), size: 522_240, sha256: "124e865dee641d8887094fe7ecc1c043e0ee8b38341290a3bb12329902a61a23" },
            AudFile { name: "config.json", url: canora_url!("config.json"), size: 2_542, sha256: "e4da95d48ae0f937adeda8dd99a804941913327e6d7607a7a15de11abb69a120" },
            AudFile { name: "NOTICE", url: canora_url!("NOTICE"), size: 255, sha256: "9ea8a9db4c5481d79bddc37aae8546c26813c16edfef55925ef3daac744adb82" },
            AudFile { name: "LICENSE", url: canora_url!("LICENSE"), size: 11_358, sha256: "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30" },
        ],
        langs: &["pt-BR"],
        planned: &[],
        voices: &[AudVoice { id: "beatriz", label: "Beatriz", gender: "female" }, AudVoice { id: "rafael", label: "Rafael", gender: "male" }],
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/empiriolabsai/canora-portuguese",
        license_note: "Apache License 2.0: free to use, including commercially; the NOTICE file of the maker travels with the model. The voice is synthetic.",
        credits: &[
            "Canora Portuguese by EmpirioLabs.ai, Apache License 2.0: a modified version of hexgrad/Kokoro-82M (Apache License 2.0); the NOTICE file of the repository is kept next to the model.",
            "Kokoro training audio credits: Koniwa tnc (CC BY 3.0) and SIWIS (CC BY 4.0).",
            "The architecture follows StyleTTS 2 (MIT) with a PL-BERT text encoder (MIT).",
        ],
        maker_request: "The maker asks that the voice is not used to impersonate a person or to mislead listeners about whether speech is synthetic. This is a request of the model card, not a term of the licence.",
        min_ram_mb: 1200,
        speed_note: "slow: about 4 to 7 seconds of work for each second of speech on a 2-core laptop (few runs); a faster computer takes less",
        experimental: false,
        available: true,
        unavailable: "",
        approx_size: 0,
    },
    // Supertonic 3 (Supertone Inc., 2026): 31 languages from ONE folder, no text-to-phoneme step (the text goes in as characters), four float32 graphs that
    // run in the own interpreter, ten preset voices, 44.1 kHz. The licence is BigScience OpenRAIL-M: use is free, including commercially, but the licence lists
    // forbidden uses (Attachment A) that the card shows. The hashes are the ones of the files at the pinned revision (the large files: the SHA-256 of the Hub
    // listing; the small ones: hashed as downloaded data). The graphs and the pipeline: `src/audiogen/supertonic.rs`.
    AudEntry {
        id: "supertonic-3",
        name: "Supertonic 3 (31 languages)",
        family: "flow matching + vocoder, 4 graphs, ~99M",
        files: &[
            AudFile { name: "duration_predictor.onnx", url: supertonic_url!("onnx/duration_predictor.onnx"), size: 3_700_147, sha256: "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db" },
            AudFile { name: "text_encoder.onnx", url: supertonic_url!("onnx/text_encoder.onnx"), size: 36_416_150, sha256: "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff" },
            AudFile { name: "vector_estimator.onnx", url: supertonic_url!("onnx/vector_estimator.onnx"), size: 256_534_781, sha256: "883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c" },
            AudFile { name: "vocoder.onnx", url: supertonic_url!("onnx/vocoder.onnx"), size: 101_424_195, sha256: "085de76dd8e8d5836d6ca66826601f615939218f90e519f70ee8a36ed2a4c4ba" },
            AudFile { name: "tts.json", url: supertonic_url!("onnx/tts.json"), size: 8_253, sha256: "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09" },
            AudFile { name: "unicode_indexer.json", url: supertonic_url!("onnx/unicode_indexer.json"), size: 277_676, sha256: "9bf7346e43883a81f8645c81224f786d43c5b57f3641f6e7671a7d6c493cb24f" },
            AudFile { name: "F1.json", url: supertonic_url!("voice_styles/F1.json"), size: 292_046, sha256: "bbdec6ee00231c2c742ad05483df5334cab3b52fda3ba38e6a07059c4563dbc2" },
            AudFile { name: "F2.json", url: supertonic_url!("voice_styles/F2.json"), size: 292_423, sha256: "7c722c6a72707b1a77f035d67f0d1351ba187738e06f7683e8c72b1df3477fc6" },
            AudFile { name: "F3.json", url: supertonic_url!("voice_styles/F3.json"), size: 290_794, sha256: "12f6ef2573baa2defa1128069cb59f203e3ab67c92af77b42df8a0e3a2f7c6ab" },
            AudFile { name: "F4.json", url: supertonic_url!("voice_styles/F4.json"), size: 291_808, sha256: "c2fa764c1225a76dfc3e2c73e8aa4f70d9ee48793860eb34c295fff01c2e032b" },
            AudFile { name: "F5.json", url: supertonic_url!("voice_styles/F5.json"), size: 291_479, sha256: "45966e73316415626cf41a7d1c6f3b4c70dbc1ba2bee5c1978ef0ce33244fc8d" },
            AudFile { name: "M1.json", url: supertonic_url!("voice_styles/M1.json"), size: 291_748, sha256: "e35604687f5d23694b8e91593a93eec0e4eca6c0b02bb8ed69139ab2ea6b0a5b" },
            AudFile { name: "M2.json", url: supertonic_url!("voice_styles/M2.json"), size: 292_055, sha256: "b76cbf62bac707c710cf0ae5aba5e31eea1a6339a9734bfae33ab98499534a50" },
            AudFile { name: "M3.json", url: supertonic_url!("voice_styles/M3.json"), size: 290_198, sha256: "ea1ac35ccb91b0d7ecad533a2fbd0eec10c91513d8951e3b25fbba99954e159b" },
            AudFile { name: "M4.json", url: supertonic_url!("voice_styles/M4.json"), size: 291_522, sha256: "ca8eefad4fcd989c9379032ff3e50738adc547eeb5e221b82593a6d7b3bac303" },
            AudFile { name: "M5.json", url: supertonic_url!("voice_styles/M5.json"), size: 291_469, sha256: "dd22b92740314321f8ae11c5e87f8dd60d060f15dd3a632b5adf77f471f77af2" },
            AudFile { name: "LICENSE", url: supertonic_url!("LICENSE"), size: 15_007, sha256: "0d944a9110fed9a9602d60e0423a272903e7bd21ab060490774efc77c2275e9f" },
        ],
        langs: &["en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi"],
        planned: &[],
        voices: &[AudVoice { id: "F1", label: "Female 1", gender: "female" }, AudVoice { id: "F2", label: "Female 2", gender: "female" }, AudVoice { id: "F3", label: "Female 3", gender: "female" }, AudVoice { id: "F4", label: "Female 4", gender: "female" }, AudVoice { id: "F5", label: "Female 5", gender: "female" }, AudVoice { id: "M1", label: "Male 1", gender: "male" }, AudVoice { id: "M2", label: "Male 2", gender: "male" }, AudVoice { id: "M3", label: "Male 3", gender: "male" }, AudVoice { id: "M4", label: "Male 4", gender: "male" }, AudVoice { id: "M5", label: "Male 5", gender: "male" }],
        sample_rate: 44_100,
        license: "BigScience OpenRAIL-M",
        license_url: "https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE",
        license_note: "Free to use, including commercially, but the licence forbids some uses: breaking the law, harming minors, harmful falsehoods or personal data, publishing speech without saying that a machine made it, imitating a real person without their consent, discrimination, medical advice, and decisions of justice, police or immigration. You answer for what you make; if you share the model you must pass these limits on.",
        credits: &[
            "Supertonic 3 by Supertone Inc., BigScience OpenRAIL-M v1.0 (the full text, with the list of forbidden uses, is the LICENSE file kept next to the model): https://huggingface.co/Supertone/supertonic-3",
            "The ten voices are the preset voices of the open package (F1 to F5, M1 to M5); cloning a voice needs the maker's own paid service and is not part of Buriti.",
        ],
        maker_request: "",
        min_ram_mb: 1200,
        speed_note: "not measured: it has not run on real weights in Buriti yet. About 99 million parameters in four graphs and 8 refinement steps per sentence: expect a few seconds for a sentence on a laptop processor, slower than the Kitten voices",
        experimental: true,
        available: true,
        unavailable: "",
        approx_size: 0,
    },
];

// the entries of the other languages of the three models (generated)
include!("audiogen_catalog_gen.rs");
// Kokoro 82M, one entry per language (a71, generated)
include!("audiogen_catalog_kokoro.rs");
// single-language VITS voices for interface languages that had none (a74)
include!("audiogen_catalog_vits.rs");

/// A small fake entry for the tests (never in the real catalog).
#[cfg(test)]
pub static TEST_ENTRY: AudEntry = AudEntry {
    id: "test-voice",
    name: "Test voice",
    family: "test",
    files: &[
        AudFile { name: "model.onnx", url: "https://huggingface.co/test/test-voice/resolve/main/model.onnx", size: 11, sha256: "1111111111111111111111111111111111111111111111111111111111111111" },
        AudFile { name: "config.json", url: "https://huggingface.co/test/test-voice/resolve/main/config.json", size: 2, sha256: "2222222222222222222222222222222222222222222222222222222222222222" },
    ],
    langs: &["pt-BR"],
    planned: &["en"],
    voices: &[AudVoice { id: "ana", label: "Ana", gender: "female" }, AudVoice { id: "bia", label: "Bia", gender: "male" }],
    sample_rate: 24_000,
    license: "Apache License 2.0",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    credits: &["Test credit."],
    maker_request: "",
    min_ram_mb: 100,
    speed_note: "Test estimate.",
    experimental: true,
    available: true,
    unavailable: "",
    approx_size: 0,
};

/// A listed-only entry for the tests: it cannot be downloaded and says why (no real entry is in that state any more).
#[cfg(test)]
pub static TEST_NOT_READY: AudEntry = AudEntry {
    id: "test-not-ready",
    name: "Test not ready",
    files: &[],
    available: false,
    unavailable: "Not ready yet: a test entry that cannot be downloaded.",
    approx_size: 50_000_000,
    credits: &["Kokoro training audio credits: Koniwa tnc (CC BY 3.0) and SIWIS (CC BY 4.0)."],
    maker_request: "Please do not use the voice to impersonate a person.",
    ..TEST_ENTRY_BASE
};

/// A fake entry that needs more memory than any test machine has.
#[cfg(test)]
pub static TEST_HUGE: AudEntry = AudEntry {
    id: "test-huge-voice",
    name: "Test huge voice",
    min_ram_mb: 10_000_000,
    ..TEST_ENTRY_BASE
};

#[cfg(test)]
const TEST_ENTRY_BASE: AudEntry = AudEntry {
    id: "",
    name: "",
    family: "test",
    files: &[AudFile { name: "model.onnx", url: "https://huggingface.co/test/huge/resolve/main/model.onnx", size: 5, sha256: "3333333333333333333333333333333333333333333333333333333333333333" }],
    langs: &["pt-BR"],
    planned: &[],
    voices: &[AudVoice { id: "ana", label: "Ana", gender: "female" }],
    sample_rate: 24_000,
    license: "Apache License 2.0",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    credits: &[],
    maker_request: "",
    min_ram_mb: 100,
    speed_note: "Test estimate.",
    experimental: true,
    available: true,
    unavailable: "",
    approx_size: 0,
};

/// Entries the tests add at run time (leaked, never removed).
#[cfg(test)]
pub static EXTRA: std::sync::Mutex<Vec<&'static AudEntry>> = std::sync::Mutex::new(Vec::new());

pub fn all() -> Vec<&'static AudEntry> {
    let mut v: Vec<&'static AudEntry> = CATALOG.iter().chain(LANG_ENTRIES.iter()).chain(KOKORO_ENTRIES.iter()).chain(VITS_ENTRIES.iter()).collect();
    #[cfg(test)]
    {
        v.push(&TEST_ENTRY);
        v.push(&TEST_HUGE);
        v.push(&TEST_NOT_READY);
        v.extend(EXTRA.lock().unwrap_or_else(|e| e.into_inner()).iter().copied());
    }
    v
}

pub fn find(id: &str) -> Option<&'static AudEntry> {
    all().into_iter().find(|e| e.id == id)
}

/// The entry named by a `model` field: the id or the display name (any case). Nothing else: a model must be NAMED, there is no default.
pub fn find_loose(s: &str) -> Option<&'static AudEntry> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    all().into_iter().find(|e| e.id == s || e.name.eq_ignore_ascii_case(s))
}

/// `models/audiogen/<id>`.
pub fn folder_of(models: &Path, id: &str) -> PathBuf {
    models.join("audiogen").join(id)
}

/// Installed = the folder holds every file of the entry (the download renames the folder into place only when all are verified).
pub fn is_installed(models: &Path, e: &AudEntry) -> bool {
    if e.files.is_empty() {
        return false;
    }
    let dir = folder_of(models, e.id);
    dir.is_dir() && e.files.iter().all(|f| dir.join(f.name).is_file())
}

/// The catalog language code a request asks for, matched loosely (`pt`, `pt-br`, `PT_BR` are Brazilian Portuguese). `None` = not a code.
pub fn canonical_lang(s: &str) -> Option<String> {
    let t = s.trim().replace('_', "-").to_ascii_lowercase();
    if t.is_empty() || t.len() > 12 || !t.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') {
        return None;
    }
    Some(match t.as_str() {
        "pt" | "pt-br" => "pt-BR".to_string(),
        "en" | "en-us" => "en-US".to_string(),
        "es" | "es-es" => "es-ES".to_string(),
        other => {
            let mut parts = other.splitn(2, '-');
            let l = parts.next().unwrap_or("").to_string();
            match parts.next() {
                Some(r) => format!("{l}-{}", r.to_ascii_uppercase()),
                None => l,
            }
        }
    })
}

/// True when the entry can speak `lang` now.
pub fn speaks(e: &AudEntry, lang: &str) -> bool {
    if e.langs.iter().any(|l| l.eq_ignore_ascii_case(lang)) {
        return true;
    }
    // Supertonic lists plain language codes ("pt", "fr") and speaks every region of them ("pt-BR", "fr-CA"); the Kitten entries stay exact
    if e.id.starts_with("supertonic") {
        let base = lang.trim().replace('_', "-").to_ascii_lowercase();
        let base = base.split('-').next().unwrap_or("");
        return e.langs.iter().any(|l| l.eq_ignore_ascii_case(base));
    }
    false
}

pub fn license_apache_url() -> &'static str {
    APACHE_URL
}
