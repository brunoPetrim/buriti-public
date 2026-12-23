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
    /// true while the model has never run on real weights (all of them today)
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

const NANO_PLANNED: &[&str] = &["de", "en", "es", "fr", "hi", "it", "ru"];
const MINI_PLANNED: &[&str] = &["da", "de", "en", "es", "fi", "fr", "hi", "it", "ja", "ko", "nl", "ru", "sv", "sw", "tr"];

/// Pinned revisions of the three repositories (the commit the hashes were read at).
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
        planned: NANO_PLANNED,
        voices: KITTEN_VOICES_PT,
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/KittenML/kitten-tts-2-nano",
        license_note: "Free to use, including commercially, under the Apache License 2.0 (keep the notices listed under Credits when you share the model). The maker does not say what audio the voices were trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: KITTEN_CREDITS,
        maker_request: "",
        min_ram_mb: 400,
        speed_note: "about half a second or less for ten seconds of speech on a 2-core laptop processor (an estimate from the arithmetic of the model, nothing was run); the smallest and fastest voice, a little less natural than Mini",
        experimental: true,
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
        planned: NANO_PLANNED,
        voices: KITTEN_VOICES_PT,
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/KittenML/kitten-tts-2-pico",
        license_note: "Free to use, including commercially, under the Apache License 2.0 (keep the notices listed under Credits when you share the model). The maker does not say what audio the voices were trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: KITTEN_CREDITS,
        maker_request: "",
        min_ram_mb: 300,
        speed_note: "about a quarter of a second for ten seconds of speech on a 2-core laptop processor (an estimate from the arithmetic of the model, nothing was run); the smallest download of all, with the least natural voice of the three",
        experimental: true,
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
        planned: MINI_PLANNED,
        voices: KITTEN_MINI_VOICES_PT,
        sample_rate: 24_000,
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/KittenML/kitten-tts-2-mini",
        license_note: "Free to use, including commercially, under the Apache License 2.0 (keep the notices listed under Credits when you share the model). The maker does not say what audio the voices were trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: KITTEN_CREDITS,
        maker_request: "",
        min_ram_mb: 1200,
        speed_note: "about five to nine seconds for ten seconds of speech on a 2-core laptop processor, so it can be slower than real time here (an estimate from the arithmetic of the model, nothing was run); the most natural of the three",
        experimental: true,
        available: true,
        unavailable: "",
        approx_size: 0,
    },
    // Listed, not downloadable: its graph needs about 17 operators the interpreter does not have yet (Loop, If, Sequence, InstanceNormalization,
    // TopK, ScatterND ...), and the int8 file of the maker is clearly worse (UTMOS 3.43 against 4.19), so it will ship from the 163.5 MB fp16 file.
    AudEntry {
        id: "canora-portuguese",
        name: "Canora Portuguese (Kokoro fine-tune)",
        family: "StyleTTS 2 / iSTFTNet, 82M",
        files: &[],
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
        speed_note: "not known: it has not run in Buriti",
        experimental: true,
        available: false,
        unavailable: "Not ready yet: its graph needs operators that Buriti's engine does not have, and the maker's int8 file is worse in quality, so it will come from the 163 MB fp16 file.",
        approx_size: 163_500_000,
    },
];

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
    let mut v: Vec<&'static AudEntry> = CATALOG.iter().collect();
    #[cfg(test)]
    {
        v.push(&TEST_ENTRY);
        v.push(&TEST_HUGE);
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
    e.langs.iter().any(|l| l.eq_ignore_ascii_case(lang))
}

pub fn license_apache_url() -> &'static str {
    APACHE_URL
}
